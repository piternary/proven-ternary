# Setting up the KV260 board

Everything here was tested on an AMD Kria KV260 with Canonical's Ubuntu 22.04 image (kernel 5.15.0-1020-xilinx-zynqmp)
and the board's original 2020.2 boot firmware. Ubuntu 24.04 would need a boot firmware update first.

## 1. Access from the PC

- The scripts reach the board as `ssh kria`. Set `KV260_HOST` to use another name. Add a `Host kria` entry to
  `~/.ssh/config` with the board's address, user `ubuntu` and a key (BatchMode: no password prompts).
- The scripts use `sudo` on the board: `/dev/mem`, the DMA heap and loading bitstreams. They need passwordless sudo
  for that user (`/etc/sudoers.d/`).
- The board needs no internet. Everything is copied from the PC, and the C helpers are compiled on the board with
  its own gcc.

## 2. A larger DMA area (needed for the 7B/8B models)

The engines read weights from physically contiguous DMA memory (`/dev/dma_heap/reserved`, the CMA area). Ubuntu's
Kria boot script sets `cma=1000M`, which is enough for BitNet 2B4T. Falcon3-7B and BitCPM-8B need about 1600 MiB.

```
sudo cp /etc/default/flash-kernel /etc/default/flash-kernel.orig
sudo sed -i 's/^LINUX_KERNEL_CMDLINE=.*/LINUX_KERNEL_CMDLINE="cma=1600M"/' /etc/default/flash-kernel
sudo flash-kernel
sudo reboot
dmesg | grep "cma: Reserved"         # expect: Reserved 1600 MiB
```

The kernel uses the last `cma=` on its command line, so this value wins over the script's 1000M. About 1616 MiB is
the ceiling on this board: the area must fit below the device tree and the ramdisk in low DDR, inside the DMA zone.
Before any change, `python3 falcon/run_falcon.py --check` prints the current setting, the ramdisk size and the
estimated ceiling. It changes nothing.

## 3. Storage for the large model files

The 7B/8B board files take 3–3.4 GB. If the microSD card is too small, use a USB stick formatted on the PC as ext4
with the label `ternary`. `^orphan_file` lets the board's 5.15 kernel mount it.

```
sudo mkfs.ext4 -O ^orphan_file -L ternary /dev/sdX1          # on the PC; check the device name first!
sudo mkdir -p /mnt/ternary && sudo mount -o noatime LABEL=ternary /mnt/ternary   # on the board, after every reboot
```

The run scripts copy a file only when its SHA-256 on the board differs. BitCPM's folder is `BITCPM_BOARD_DIR`, which
defaults to `/mnt/ternary/bitcpm-data`. Falcon's is `FALCON_BOARD_DATA`: it defaults to `runs/falcon/data` in the
home folder, so set `FALCON_BOARD_DATA=/mnt/ternary/falcon-data` to use the stick.

## 4. Things this board taught us (the scripts already handle them)

- **The fabric clock pl_clk0 cannot be raised above 100 MHz** on this kernel and firmware: setting its rate is
  silently ignored. The engine bitstreams make their 250 MHz clock with an MMCM from the 100 MHz input. Every run
  *measures* the engine clock and fails if it is more than 1% off.
- **Syncing a DMA buffer does not maintain the CPU cache.** On `/dev/dma_heap/reserved` buffers, the sync ioctl does
  no cache maintenance when no device is attached. The host code flushes and invalidates the range explicitly
  (`DC CIVAC`) around every hand-over between the CPU and the engines.
- **DMA allocation can fail with free memory showing.** Page-cache pages sit in the CMA area until an allocation
  moves them out, so the scripts drop the page cache before allocating. On a board that has been up for a long
  time, allocation can also fail transiently; the BitCPM script retries up to 8 times, and a reboot clears it.
- **Ubuntu's unattended upgrades slow the CPU baselines.** Time on an idle board (`cat /proc/loadavg`).

## 5. First run

```
cd ternary-step3
python3 board/make_board.py hw16 designs/hw16_cse_skew4.tdl --build --board   # build, load, check, sweep
python3 engine/build_eng.py --engines 4 --board                                # one real layer on 4 engines
```

**Fan.** The KV260's fan signal goes through the FPGA. AMD's default design (`k26-starter-kits`) connects it; this
project's designs don't, so the fan runs at full speed while one of them is loaded. Every run script loads
`k26-starter-kits` again when it ends (`board/board_fan.py`; set `KV260_KEEP_APP=1` to keep the design loaded). After a
run that was killed: `python3 board/board_fan.py`, or on the board `sudo xmutil unloadapp && sudo xmutil loadapp
k26-starter-kits`.
