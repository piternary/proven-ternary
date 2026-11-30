"""Vivado build + packaging for the KV260 board (called by make_board.py --build).

Block design: Zynq UltraScale+ PS (M_AXI_HPM0_FPD, 128-bit, pl_clk0 = 100 MHz)
  -> SmartConnect -> tern_axi (0xA000_0000, 64 KB) and Clocking Wizard with AXI dynamic
  reconfiguration (0xA001_0000, 64 KB). clk_wiz: 100 MHz in, clk_out1 = fclk (built for
  400 MHz, so the placer aims high; Linux reprograms it at run time).
Outputs in board/out/<design>/pkg/:
  <app>/<app>.bit.bin, <app>.dtbo, shell.json  -> /lib/firmware/xilinx/<app>/ on the board
  kv260_ternary.py, expected.json, install.sh
"""
import json, os, shutil, subprocess, sys, tarfile, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "pnr"))
import vivado
import make_board as mb

FCLK_BUILD_MHZ = 400


def build_tcl(files, xdc):
    flist = " ".join("{" + f + "}" for f in files)
    return f"""set_param general.maxThreads 8
create_project -force board proj -part {vivado.PART}
add_files -norecurse [list {flist}]
add_files -fileset constrs_1 -norecurse {{{xdc}}}
set_property USED_IN_SYNTHESIS false [get_files {xdc}]
set_property PROCESSING_ORDER LATE [get_files {xdc}]
update_compile_order -fileset sources_1
create_bd_design sys
set ps [create_bd_cell -type ip -vlnv [lindex [lsort [get_ipdefs -all xilinx.com:ip:zynq_ultra_ps_e:*]] end] ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {{1}} CONFIG.PSU__USE__M_AXI_GP1 {{0}} CONFIG.PSU__USE__M_AXI_GP2 {{0}} \\
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {{128}} CONFIG.PSU__FPGA_PL0_ENABLE {{1}} \\
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {{100}}] $ps
create_bd_cell -type module -reference tern_axi tern
set cw [create_bd_cell -type ip -vlnv [lindex [lsort [get_ipdefs -all xilinx.com:ip:clk_wiz:*]] end] clkw]
set_property -dict [list CONFIG.USE_DYN_RECONFIG {{true}} CONFIG.INTERFACE_SELECTION {{Enable_AXI}} \\
    CONFIG.PRIM_SOURCE {{No_buffer}} CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {{{FCLK_BUILD_MHZ}}} \\
    CONFIG.USE_LOCKED {{true}} CONFIG.USE_RESET {{false}}] $cw
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {{Auto}} Clk_slave {{Auto}} Clk_xbar {{Auto}} \\
    Master {{/ps/M_AXI_HPM0_FPD}} Slave {{/tern/s_axi}} ddr_seg {{Auto}} intc_ip {{New AXI SmartConnect}} master_apm {{0}}] \\
    [get_bd_intf_pins tern/s_axi]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {{Auto}} Clk_slave {{Auto}} Clk_xbar {{Auto}} \\
    Master {{/ps/M_AXI_HPM0_FPD}} Slave {{/clkw/s_axi_lite}} ddr_seg {{Auto}} intc_ip {{Auto}} master_apm {{0}}] \\
    [get_bd_intf_pins clkw/s_axi_lite]
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins clkw/clk_in1]
connect_bd_net [get_bd_pins clkw/clk_out1] [get_bd_pins tern/fclk]
connect_bd_net [get_bd_pins clkw/locked] [get_bd_pins tern/locked]
assign_bd_address
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {{
    if {{[string match *tern* $seg]}} {{ set_property range 64K $seg; set_property offset 0xA0000000 $seg }}
}}
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {{
    if {{[string match *clkw* $seg]}} {{ set_property range 64K $seg; set_property offset 0xA0010000 $seg }}
}}
set f [open addresses.txt w]
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {{
    puts $f "$seg [get_property offset $seg] [get_property range $seg]"
}}
close $f
validate_bd_design
save_bd_design
set w [make_wrapper -files [get_files sys.bd] -top]
add_files -norecurse $w
set_property top sys_wrapper [current_fileset]
update_compile_order -fileset sources_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {{[get_property PROGRESS [get_runs impl_1]] != "100%"}} {{ error "implementation did not finish" }}
open_run impl_1
report_timing_summary -max_paths 5 -file timing_summary.txt
report_utilization -file util.txt
report_clock_interaction -file clock_interaction.txt
set f [open clocks.txt w]
foreach c [get_clocks] {{
    set p [get_timing_paths -group $c -max_paths 1 -setup]
    if {{[llength $p]}} {{
        puts $f "CLOCK [get_property NAME $c] period [get_property PERIOD $c] slack [get_property SLACK $p] levels [get_property LOGIC_LEVELS $p] start [get_property STARTPOINT_PIN $p] end [get_property ENDPOINT_PIN $p]"
    }}
}}
close $f
set tc [get_cells -hier -filter {{ORIG_REF_NAME == tern_axi || REF_NAME == tern_axi}}]
write_verilog -force -mode funcsim -cell [lindex $tc 0] tern_net.v
file copy -force [get_property DIRECTORY [get_runs impl_1]]/sys_wrapper.bit sys_wrapper.bit
"""


XDC = """# fclk (MMCM output, reprogrammed at run time) and the 100 MHz AXI clock: only static
# values and 2-flip-flop synchronized flags cross between them (see tern_axi).
set_clock_groups -asynchronous -group [get_clocks -filter {NAME =~ clk_pl_0*}] -group [get_clocks -filter {NAME =~ clk_out1*}]
"""

DTSI = """/dts-v1/;
/plugin/;
&fpga_full {{
    firmware-name = "{app}.bit.bin";
    pid = <0x0>;
    resets = <&zynqmp_reset 116>, <&zynqmp_reset 117>, <&zynqmp_reset 118>, <&zynqmp_reset 119>;
    uid = <0x0>;
}};
&amba {{
    afi0: afi0 {{
        compatible = "xlnx,afi-fpga";
        config-afi = <0 0>, <1 0>, <2 0>, <3 0>, <4 0>, <5 0>, <6 0>, <7 0>, <8 0>, <9 0>, <10 0>, <11 0>, <12 0>, <13 0>, <14 0xa00>, <15 0x000>;
    }};
    clocking0: clocking0 {{
        #clock-cells = <0>;
        assigned-clock-rates = <99999001>;
        assigned-clocks = <&zynqmp_clk 71>;
        clock-output-names = "fabric_clk";
        clocks = <&zynqmp_clk 71>;
        compatible = "xlnx,fclk";
    }};
}};
"""

INSTALL = """#!/bin/sh
# Run ON THE BOARD from this folder:  sudo sh install.sh
set -e
mkdir -p /lib/firmware/xilinx/{app}
cp {app}/{app}.bit.bin {app}/{app}.dtbo {app}/shell.json /lib/firmware/xilinx/{app}/
xmutil unloadapp || true
xmutil loadapp {app}
echo "loaded {app}; now: sudo python3 kv260_ternary.py check"
"""


def netlist_check(judge, out, C, g, log=print):
    """Simulate the ROUTED tern_axi netlist (what is in the bitstream; written by Vivado as
    tern_net.v) with xsim: manual vectors and two self-test checksums against the numpy
    model; then the same with a planted wrong expected bit, which must be caught."""
    out = os.path.abspath(out)
    viv = vivado.find_vivado()
    bindir = os.path.dirname(viv)
    glbl = os.path.join(os.path.dirname(bindir), "data", "verilog", "src", "glbl.v")
    mod = next(l.split()[1] for l in open(os.path.join(out, "tern_net.v")) if l.startswith("module ") and l.split()[1].endswith("tern_axi"))
    runs = [(s, n, mb.model_misr(g, C, s, n)) for s, n in ((1, 600), (2, 600))]
    vectors = judge.chip_vectors(6)
    ok = True
    for label, bad, want in (("routed netlist", None, True), ("routed netlist, planted wrong expected bit", 3, False)):
        t0 = time.time()
        open(os.path.join(out, "tb_net.v"), "w").write(mb.tb_v(g, vectors, runs, 2597, bad, dut_module=mod, meter=False, netlist=True))
        txt = ""
        for cmd in ([os.path.join(bindir, "xvlog"), "tern_net.v", "tb_net.v", glbl],
                    [os.path.join(bindir, "xelab"), "-L", "unisims_ver", "tb", "glbl", "-s", "net_snap"],
                    [os.path.join(bindir, "xsim"), "net_snap", "-R"]):
            r = subprocess.run(cmd, cwd=out, env=vivado.vivado_env(), capture_output=True, text=True, timeout=7200)
            txt += r.stdout + r.stderr
            if r.returncode:
                raise RuntimeError(f"{os.path.basename(cmd[0])} failed:\n{txt[-2000:]}")
        passed = "TB PASS" in txt
        good = passed == want
        first = next((l.strip() for l in txt.splitlines() if "MISMATCH" in l), "")
        log(f"  {'ok  ' if good else 'FAIL'}  {label}: {'TB PASS' if passed else 'mismatch caught: ' + first} ({time.time() - t0:.0f} s)")
        ok &= good
    return ok


def build(judge, out, gen, lat, C, g, name, problem):
    out = os.path.abspath(out)
    app = f"ternary-{problem}"
    clocked = "trit_reg" in open(gen).read()
    tv = os.path.join(out, "tern_axi.v")
    open(tv, "w").write(mb.tern_axi_v(g, lat, judge.TOP, clocked))
    xdc = os.path.join(out, "clocks.xdc")
    open(xdc, "w").write(XDC)
    files = [vivado.rel(f, out) for f in list(judge.LIB) + [gen, tv]]
    open(os.path.join(out, "build.tcl"), "w").write(build_tcl(files, "clocks.xdc"))
    viv = vivado.find_vivado()
    if not viv:
        sys.exit("Vivado not found")
    t0 = time.time()
    print(f"  Vivado: block design + synthesis + implementation + bitstream (target fclk {FCLK_BUILD_MHZ} MHz) ...", flush=True)
    p = subprocess.run([viv, "-mode", "batch", "-nojournal", "-log", "build.log", "-source", "build.tcl"],
                       cwd=out, env=vivado.vivado_env(), capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(os.path.join(out, "sys_wrapper.bit")):
        tail = (p.stdout + p.stderr)[-3000:]
        sys.exit(f"Vivado build failed (code {p.returncode}) after {time.time() - t0:.0f} s:\n{tail}")
    print(f"  Vivado build {time.time() - t0:.0f} s", flush=True)
    for line in open(os.path.join(out, "addresses.txt")):
        print("   ", line.strip())
    for line in open(os.path.join(out, "clocks.txt")):
        print("   ", line.strip())
    if not netlist_check(judge, out, C, g, log=lambda m: print(m, flush=True)):
        sys.exit("The routed netlist check FAILED: not packaging this bitstream.")
    # bitstream -> .bit.bin (the format Linux's FPGA manager loads)
    bif = os.path.join(out, "bit.bif")
    open(bif, "w").write("all:\n{\n    [destination_device = pl] sys_wrapper.bit\n}\n")
    bootgen = os.path.join(os.path.dirname(viv), "bootgen")
    r = subprocess.run([bootgen, "-image", "bit.bif", "-arch", "zynqmp", "-process_bitstream", "bin", "-w", "on"],
                       cwd=out, env=vivado.vivado_env(), capture_output=True, text=True)
    if r.returncode or not os.path.exists(os.path.join(out, "sys_wrapper.bit.bin")):
        sys.exit("bootgen failed:\n" + (r.stdout + r.stderr)[-1500:])
    pkg = os.path.join(out, "pkg")
    appdir = os.path.join(pkg, app)
    os.makedirs(appdir, exist_ok=True)
    shutil.copy(os.path.join(out, "sys_wrapper.bit.bin"), os.path.join(appdir, f"{app}.bit.bin"))
    dtsi = os.path.join(out, f"{app}.dtsi")
    open(dtsi, "w").write(DTSI.format(app=app))
    dtc = os.path.join(os.path.dirname(viv), "dtc")
    r = subprocess.run([dtc, "-@", "-O", "dtb", "-o", os.path.join(appdir, f"{app}.dtbo"), dtsi],
                       env=vivado.vivado_env(), capture_output=True, text=True)
    if r.returncode:
        sys.exit("dtc failed:\n" + r.stderr[-1500:])
    json.dump({"shell_type": "XRT_FLAT", "num_slots": "1"}, open(os.path.join(appdir, "shell.json"), "w"))
    # expected results, computed on the PC from the weights only
    t0 = time.time()
    n = 32768 if g["NI"] < 2000 else 8192
    exp = dict(problem=problem, design=name, app=app, latency=lat, geometry=g, weights=C, id=mb.ID,
               gate=mb.GATE, regs=mb.REGS, base=mb.BASE, clkw=mb.CLKW,
               vectors=[[hex(i), hex(o)] for i, o in judge.chip_vectors(20)],
               selftest=[[s, n, hex(mb.model_misr(g, C, s, n))] for s in (1, 2, 3, 4, 5)],
               built=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(exp, open(os.path.join(pkg, "expected.json"), "w"))
    print(f"  expected checksums for 5 self-test seeds ({n} cycles each) computed in {time.time() - t0:.0f} s", flush=True)
    shutil.copy(os.path.join(HERE, "board", "kv260_ternary.py"), pkg)
    open(os.path.join(pkg, "install.sh"), "w").write(INSTALL.format(app=app))
    tgz = os.path.join(out, f"{app}.tar.gz")
    with tarfile.open(tgz, "w:gz") as t:
        t.add(pkg, arcname=app)
    print(f"  package: {os.path.relpath(tgz, HERE)}", flush=True)
    return tgz
