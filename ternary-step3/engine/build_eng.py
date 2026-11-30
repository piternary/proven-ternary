#!/usr/bin/env python3
"""Build the ternary engine for the KV260 and (optionally) run it on the board.

    python3 engine/build_eng.py              prove the core, simulate (eng_sim checks), Vivado bitstream
                                             (~15 min), routed-netlist check in xsim, package
    python3 engine/build_eng.py --board      the same, then run it on the board (ssh kria): engine/run_eng.py
    python3 engine/build_eng.py --board-only run the existing package on the board
    python3 engine/build_eng.py --after-vivado [--board]   redo the checks + package on engine/out's routed design
                                             (refused if any source changed since that Vivado build)
    ... --engines N                          N copies of the engine (N <= 4), engine i on S_AXI_HP{i}_FPD and
                                             at 0xA000_0000 + i * 64 KB; output in engine/out{N}, package
                                             ternary-eng{N} (milestone 2: four engines use all four HP ports)
    ... --engines 4 --head                   plus 4 output-layer engines (engine/head_eng.v, int8 x int16), head i at
                                             0xA004_0000 + i * 64 KB sharing HP{i} with engine i; engine/out4h,
                                             package ternary-eng4h (milestone 6)
    ... --engines 4 --head --eng5            milestone 8: the engines are tern_eng5 (engine/eng_shell5.v: 5 trits per
                                             byte, 2 tokens per pass, 5 x 16 proven core); engine/out5, package
                                             ternary-eng5 (checks: eng_sim5 before Vivado, its testbench on every
                                             routed engine)
    ... --bd-only                            only create and validate the block design (addresses.txt), no synthesis

(run from ternary-step3/; run ALONE: Vivado). Block design: Zynq UltraScale+ PS, HPM0_FPD (AXI-Lite
control, tern_eng at 0xA000_0000) and S_AXI_HP0_FPD (128-bit, the engine's AXI4 read master, through
a SmartConnect) to DDR; one clock: an MMCM makes ENG_MHZ from pl_clk0 (100 MHz). The build refuses a bitstream whose timing
fails (negative slack) or whose routed netlist does not match numpy. Written 18 Nov 2026."""
import json, os, re, shutil, subprocess, sys, tarfile, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engine"))
sys.path.insert(0, os.path.join(HERE, "pnr"))
import vivado
import eng_data as D
import eng_sim

ENG_MHZ = 250
APP = "ternary-eng"
OUT = os.path.join(HERE, "engine", "out")
NENG = 1
HEAD = False
E5 = False                                   # milestone 8: tern_eng5 engines


def eng_module():
    return "tern_eng5" if E5 else "tern_eng"


def configure(n, head=False, eng5=False):
    """Number of engine copies: 1 = milestone 1 (engine/out, ternary-eng); N > 1 -> engine/outN, ternary-engN."""
    global NENG, APP, OUT
    if not 1 <= n <= 4:
        sys.exit("--engines: 1 to 4 (one per S_AXI_HP port)")
    global HEAD
    NENG, APP = n, "ternary-eng" if n == 1 else f"ternary-eng{n}"
    OUT = os.path.join(HERE, "engine", "out" if n == 1 else f"out{n}")
    if head:
        if n != 4:
            sys.exit("--head needs --engines 4")
        HEAD, APP, OUT = True, APP + "h", OUT + "h"
    if eng5:
        global E5
        if not (n == 4 and head):
            sys.exit("--eng5 needs --engines 4 --head")
        E5, APP, OUT = True, "ternary-eng5", os.path.join(HERE, "engine", "out5")


def engine_names(n):
    return ["tern"] if n == 1 else [f"tern{i}" for i in range(n)]


def engines_tcl(n, lat):
    """Block-design TCL for n engines: control from HPM0 (one SmartConnect), engine i's read master to HP{i}."""
    t = []
    for i, e in enumerate(engine_names(n)):
        t.append(f"create_bd_cell -type module -reference {eng_module()} {e}\n"
                 f"set_property CONFIG.LAT {{{lat}}} [get_bd_cells {e}]\n"
                 "apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \\\n"
                 f"    Master {{/ps/M_AXI_HPM0_FPD}} Slave {{/{e}/s_axi}} ddr_seg {{Auto}} intc_ip {{{'New AXI SmartConnect' if i == 0 else 'Auto'}}} master_apm {{0}}] \\\n"
                 f"    [get_bd_intf_pins {e}/s_axi]\n"
                 "apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \\\n"
                 f"    Master {{/{e}/m_axi}} Slave {{/ps/S_AXI_HP{i}_FPD}} ddr_seg {{Auto}} intc_ip {{New AXI SmartConnect}} master_apm {{0}}] \\\n"
                 f"    [get_bd_intf_pins ps/S_AXI_HP{i}_FPD]")
    names = engine_names(n)                  # start all: engine 0's go_out to every engine's go_in
    t.append(f"connect_bd_net [get_bd_pins {names[0]}/go_out] " + " ".join(f"[get_bd_pins {e}/go_in]" for e in names))
    if HEAD:                                 # output-layer engines: control on the same HPM0 SmartConnect, head i's
        for i in range(n):                   # master on engine i's HP SmartConnect (they never run at the same time)
            h = f"head{i}"
            t.append(f"create_bd_cell -type module -reference head_eng {h}\n"
                     "apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \\\n"
                     f"    Master {{/ps/M_AXI_HPM0_FPD}} Slave {{/{h}/s_axi}} ddr_seg {{Auto}} intc_ip {{Auto}} master_apm {{0}}] \\\n"
                     f"    [get_bd_intf_pins {h}/s_axi]\n"
                     "apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \\\n"
                     f"    Master {{/{h}/m_axi}} Slave {{/ps/S_AXI_HP{i}_FPD}} ddr_seg {{Auto}} intc_ip {{Auto}} master_apm {{0}}] \\\n"
                     f"    [get_bd_intf_pins {h}/m_axi]")
        t.append("connect_bd_net [get_bd_pins head0/go_out] " + " ".join(f"[get_bd_pins head{i}/go_in]" for i in range(n)))
    return "\n".join(t)


def hp_ports_tcl(n):
    return " ".join(f"CONFIG.PSU__USE__S_AXI_GP{2 + i} {{1}} CONFIG.PSU__SAXIGP{2 + i}__DATA_WIDTH {{128}}" for i in range(n))

TCL = """set_param general.maxThreads 8
create_project -force eng proj -part {part}
add_files -norecurse [list {files}]
add_files -fileset constrs_1 -norecurse {{eng.xdc}}
set_property USED_IN_SYNTHESIS false [get_files eng.xdc]
set_property PROCESSING_ORDER LATE [get_files eng.xdc]
update_compile_order -fileset sources_1
create_bd_design sys
set ps [create_bd_cell -type ip -vlnv [lindex [lsort [get_ipdefs -all xilinx.com:ip:zynq_ultra_ps_e:*]] end] ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {{1}} CONFIG.PSU__USE__M_AXI_GP1 {{0}} CONFIG.PSU__USE__M_AXI_GP2 {{0}} \\
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {{128}} {hp} \\
    CONFIG.PSU__FPGA_PL0_ENABLE {{1}} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {{IOPLL}} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {{100}}] $ps
# (IOPLL source like the board's Linux: 99.999 MHz in Vivado's model; the default RPLL source would say 96.97)
# pl_clk0 stays at 100 MHz (this board's kernel cannot raise it: pl0_ref_div1 lacks CLK_SET_RATE_PARENT);
# an MMCM in the fabric makes the engine clock, and the engine, both SmartConnects and the PS AXI ports run on it
set cw [create_bd_cell -type ip -vlnv [lindex [lsort [get_ipdefs -all xilinx.com:ip:clk_wiz:*]] end] clkw]
set_property -dict [list CONFIG.PRIM_SOURCE {{No_buffer}} \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {{{mhz}}} CONFIG.USE_LOCKED {{true}} CONFIG.USE_RESET {{true}} CONFIG.RESET_TYPE {{ACTIVE_LOW}}] $cw
{engines}
set n [get_bd_nets -of_objects [get_bd_pins ps/pl_clk0]]
set moved {{}}
foreach p [get_bd_pins -of_objects $n] {{ if {{$p ne "/ps/pl_clk0"}} {{ lappend moved $p }} }}
foreach p $moved {{ disconnect_bd_net $n $p }}
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins clkw/clk_in1]
connect_bd_net [get_bd_pins clkw/clk_out1] {{*}}$moved
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins clkw/resetn]
foreach r [get_bd_cells -filter {{VLNV =~ *proc_sys_reset*}}] {{ connect_bd_net [get_bd_pins clkw/locked] [get_bd_pins $r/dcm_locked] }}
puts "moved to clk_out1: $moved"
assign_bd_address
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {{
    if {{[regexp {{tern([0-9]*)}} $seg -> k]}} {{
        if {{$k eq ""}} {{ set k 0 }}
        set_property range 64K $seg; set_property offset [format 0x%X [expr {{0xA0000000 + $k * 0x10000}}]] $seg
    }} elseif {{[regexp {{head([0-9]+)}} $seg -> k]}} {{
        set_property range 64K $seg; set_property offset [format 0x%X [expr {{0xA0040000 + $k * 0x10000}}]] $seg
    }}
}}
set f [open addresses.txt w]
foreach sp [get_bd_addr_spaces] {{
    foreach seg [get_bd_addr_segs -of_objects $sp] {{
        puts $f "$sp $seg [get_property offset $seg] [get_property range $seg]"
    }}
}}
close $f
validate_bd_design
save_bd_design
#BDONLY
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
report_utilization -hierarchical -file util_hier.txt
set f [open clocks.txt w]
foreach c [get_clocks] {{
    set p [get_timing_paths -group $c -max_paths 1 -setup]
    if {{[llength $p]}} {{
        puts $f "CLOCK [get_property NAME $c] period [get_property PERIOD $c] slack [get_property SLACK $p] levels [get_property LOGIC_LEVELS $p] start [get_property STARTPOINT_PIN $p] end [get_property ENDPOINT_PIN $p]"
    }}
}}
set p [get_timing_paths -hold -max_paths 1]
puts $f "HOLD slack [get_property SLACK $p]"
set tcs [lsort [get_cells -hier -filter {{ORIG_REF_NAME == tern_eng || REF_NAME == tern_eng}}]]
foreach tc $tcs {{
    set ec [get_clocks -of_objects [get_pins $tc/aclk]]
    puts $f "ENGINE_CLOCK $tc [get_property NAME $ec] period [get_property PERIOD $ec]"
}}
close $f
# every engine instance: its routed netlist, its boundary (DONT_TOUCH), the drivers of its power-optimisation inputs
set fb [open boundary.txt w]
set fp [open pwropt.txt w]
set i 0
foreach tc $tcs {{
    write_verilog -force -mode funcsim -cell $tc tern_net$i.v
    puts $fb "$i $tc DONT_TOUCH [get_property DONT_TOUCH $tc]"
    foreach pin [get_pins -quiet $tc/pwropt*] {{
        foreach d [get_pins -leaf -of [get_nets -segments [get_nets -of $pin]] -filter {{DIRECTION == OUT}}] {{
            set c [get_cells -of $d]
            puts $fp "$i [get_property REF_PIN_NAME $pin] [get_property REF_NAME $c] [get_property INIT $c] $c"
        }}
    }}
    incr i
}}
close $fb
close $fp
# output-layer engines (milestone 6): the same three records under head_* names
set hcs [lsort [get_cells -hier -filter {{ORIG_REF_NAME == head_eng || REF_NAME == head_eng}}]]
set f [open clocks.txt a]
foreach hc $hcs {{
    set ec [get_clocks -of_objects [get_pins $hc/aclk]]
    puts $f "HEAD_CLOCK $hc [get_property NAME $ec] period [get_property PERIOD $ec]"
}}
close $f
set fb [open boundary_head.txt w]
set fp [open pwropt_head.txt w]
set i 0
foreach hc $hcs {{
    write_verilog -force -mode funcsim -cell $hc head_net$i.v
    puts $fb "$i $hc DONT_TOUCH [get_property DONT_TOUCH $hc]"
    foreach pin [get_pins -quiet $hc/pwropt*] {{
        foreach d [get_pins -leaf -of [get_nets -segments [get_nets -of $pin]] -filter {{DIRECTION == OUT}}] {{
            set c [get_cells -of $d]
            puts $fp "$i [get_property REF_PIN_NAME $pin] [get_property REF_NAME $c] [get_property INIT $c] $c"
        }}
    }}
    incr i
}}
close $fb
close $fp
file copy -force [get_property DIRECTORY [get_runs impl_1]]/sys_wrapper.bit sys_wrapper.bit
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
        assigned-clock-rates = <{hz}>;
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
echo "loaded {app}; now: sudo python3 eng_board.py all"
"""


def netlist_check(out, lat, log=print):
    """Simulate EVERY routed engine instance (Vivado's tern_net<i>.v) in xsim with the eng_sim testbench."""
    cells = [l.split() for l in open(os.path.join(out, "boundary.txt")) if l.strip()]
    if len(cells) != NENG:
        raise RuntimeError(f"routed design has {len(cells)} engine instances, expected {NENG}")
    pw = {}
    for line in open(os.path.join(out, "pwropt.txt")):
        i, pin, ref, init, cell = line.split()
        pw.setdefault(int(i), []).append((pin, ref, init, cell))
    ok = True
    for i, cell, key, val in cells:
        log(f"  engine instance {i} ({cell}):")
        if (key, val) != ("DONT_TOUCH", "1"):
            raise RuntimeError(f"engine {cell} is not DONT_TOUCH in the routed design: Vivado may have optimised across its "
                               "ports (e.g. pushed an inverter into it), so its netlist alone is not a faithful model")
        ok &= netlist_check_one(out, int(i), pw.get(int(i), []), lat, log)
    return ok


def netlist_check_one(out, i, pwlines, lat, log=print):
    """One routed engine instance: a random case with bus gaps must be exact, and a planted changed weight
    must be caught in its row."""
    viv = vivado.find_vivado()
    bindir = os.path.dirname(viv)
    glbl = os.path.join(os.path.dirname(bindir), "data", "verilog", "src", "glbl.v")
    netf = f"tern_net{i}.v"
    net = open(os.path.join(out, netf)).read()
    mod = re.search(r"^module (\S*tern_eng\S*)\s*\((.*?)\);", net, re.M | re.S)
    name, allports = mod.group(1), set(re.findall(r"\b(\w+)\b", mod.group(2)))
    ports = {p for p in allports if re.match(r"(s_axi|m_axi)_", p)}
    pwropt = sorted(p for p in allports if p.startswith("pwropt"))
    unknown = allports - ports - set(pwropt) - {"aclk", "aresetn", "go_in", "go_out"}
    if unknown:
        raise RuntimeError(f"routed engine has ports the testbench does not know: {sorted(unknown)}")
    # Vivado's BRAM power optimisation may add inputs driven from outside the engine. Accept them only when
    # the build recorded their driver as proc_sys_reset's internal reset register (active high, released
    # one clock before peripheral_aresetn); the testbench drives them the same way.
    drivers = {}
    if pwropt:
        for pin, ref, init, cell in pwlines:
            drivers.setdefault(pin, []).append((ref, init, cell))
        for p in pwropt:
            d = drivers.get(p, [])
            if len(d) != 1 or d[0][0] != "FDSE" or d[0][1] != "1'b1" or not re.fullmatch(r"sys_i/rst_ps\w*/U0/SEQ/pr_reg", d[0][2]):
                raise RuntimeError(f"routed engine input {p} is driven by {d}: not the reset register the testbench models")
        log(f"  power-optimisation inputs {pwropt}: driven by {drivers[pwropt[0]][0][2]} (modelled in the testbench)")
    if E5:
        return netlist_check_one5(out, i, netf, name, ports, pwropt, lat, log)
    rng = np.random.default_rng(11)
    Wm = rng.integers(-1, 2, (64, 96)); x = rng.integers(-128, 128, 96)
    work = os.path.join(out, "netsim", f"e{i}")
    ok = True
    dma = {"mode": 3, "ctrl": 2}
    for case, label, kw, want_all in (
            ("good", "routed netlist, x from DDR, y to DDR, start all, random stalls", dict(dma), True),
            ("lite", "routed netlist, x and results over AXI-Lite", {}, True),
            ("plant", "routed netlist, PLANTED changed weight", dict(dma, corrupt=(37, 38)), False)):
        t0 = time.time()
        tbf, ng = eng_sim.case_files(case, Wm, x, lat, work, dut=name, ports=ports, pwropt=pwropt, **kw)
        tbtext = open(os.path.join(work, tbf)).read()
        missing = [p for p in pwropt if f".{p}(prst)" not in tbtext]
        if missing:
            raise RuntimeError(f"testbench leaves engine inputs {missing} unconnected")
        txt = ""
        snap = f"snap_{case}"
        for cmd in ([os.path.join(bindir, "xvlog"), os.path.relpath(os.path.join(out, netf), work), tbf, glbl],
                    [os.path.join(bindir, "xelab"), "-L", "unisims_ver", "tb", "glbl", "-s", snap],
                    [os.path.join(bindir, "xsim"), snap, "-R"]):
            r = subprocess.run(cmd, cwd=work, env=vivado.vivado_env(), capture_output=True, text=True, timeout=1800)
            txt += r.stdout + r.stderr
            if r.returncode:
                raise RuntimeError(f"{os.path.basename(cmd[0])} failed:\n{txt[-2500:]}")
        if "WATCHDOG" in txt:
            log(f"  FAIL  {label}: simulation hung (watchdog)")
            ok = False
            continue
        rows, info = eng_sim.check_output(txt, Wm, x, ng, kw.get("mode", 0))
        if want_all:
            good = rows.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0 \
                and info.get("NWRITES") == (ng if kw.get("mode", 0) & 2 else 0)
        else:
            good = (not rows.all()) and info.get("bad_rows") == [(37 % 16) * D.M + 38 // D.L]
        log(f"  {'ok  ' if good else 'FAIL'}  {label}: {info} ({time.time() - t0:.0f} s)")
        ok &= good
    return ok


def netlist_check_one5(out, i, netf, name, ports, pwropt, lat, log=print):
    """Milestone 8: one routed tern_eng5 instance with eng_sim5's testbench: two tokens with stalls on every channel and
    one token must be exact; a planted changed weight byte must show in its row only (both tokens)."""
    import eng_sim5
    viv = vivado.find_vivado()
    bindir = os.path.dirname(viv)
    glbl = os.path.join(os.path.dirname(bindir), "data", "verilog", "src", "glbl.v")
    rng = np.random.default_rng(11)
    Wm = rng.integers(-1, 2, (80, 96)); X = rng.integers(-128, 128, (2, 96))
    data, C, G = D.pack5_weights(Wm)
    beat, byte = 37, 9
    planted_byte = (data[beat * 16 + byte] + 81) % 243
    work = os.path.join(out, "netsim", f"e{i}")
    ok = True
    for case, label, Xc, kw, want_all in (
            ("good2", "routed netlist, two tokens, random stalls, start all", X, {}, True),
            ("good1", "routed netlist, one token, started by CTRL bit 0", X[:1], dict(ctrl=1), True),
            ("plant", "routed netlist, PLANTED changed weight byte", X, dict(corrupt=(beat, byte, planted_byte)), False)):
        t0 = time.time()
        eng_sim5.WORK = work
        tbf, ng, nt, ybeats = eng_sim5.case_files(case, Wm, Xc, lat, dut=name, ports=ports, pwropt=pwropt, **kw)
        tbtext = open(os.path.join(work, tbf)).read()
        missing = [p for p in pwropt if f".{p}(prst)" not in tbtext]
        if missing:
            raise RuntimeError(f"testbench leaves engine inputs {missing} unconnected")
        txt = ""
        snap = f"snap_{case}"
        for cmd in ([os.path.join(bindir, "xvlog"), os.path.relpath(os.path.join(out, netf), work), tbf, glbl],
                    [os.path.join(bindir, "xelab"), "-L", "unisims_ver", "tb", "glbl", "-s", snap],
                    [os.path.join(bindir, "xsim"), snap, "-R"]):
            r = subprocess.run(cmd, cwd=work, env=vivado.vivado_env(), capture_output=True, text=True, timeout=1800)
            txt += r.stdout + r.stderr
            if r.returncode:
                raise RuntimeError(f"{os.path.basename(cmd[0])} failed:\n{txt[-2500:]}")
        if "WATCHDOG" in txt:
            log(f"  FAIL  {label}: simulation hung (watchdog)")
            ok = False
            continue
        rows, info = eng_sim5.check_output(txt, Wm, Xc, ng, nt, ybeats)
        if want_all:
            good = rows.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0 and info.get("WBAD") == 0 \
                and info.get("pad_nonzero") == 0 and info.get("NWRITES") == ybeats
        else:
            good = info.get("STATUS") == 2 and sorted(set(r for _, r in info.get("bad_rows", []))) == [(beat % G) * 5 + 4]
        log(f"  {'ok  ' if good else 'FAIL'}  {label}: {info} ({time.time() - t0:.0f} s)")
        ok &= good
    return ok


def netlist_check_heads(out, log=print):
    """Milestone 6: simulate EVERY routed output-layer engine (head_net<i>.v) in xsim with head_sim's testbench: a random
    case with stalls on every channel and start-all must be exact; a planted changed weight must show in its row only."""
    import head_sim
    cells = [l.split() for l in open(os.path.join(out, "boundary_head.txt")) if l.strip()]
    if len(cells) != NENG:
        raise RuntimeError(f"routed design has {len(cells)} head engine instances, expected {NENG}")
    pw = {}
    for line in open(os.path.join(out, "pwropt_head.txt")):
        i, pin, ref, init, cell = line.split()
        pw.setdefault(int(i), []).append((pin, ref, init, cell))
    viv = vivado.find_vivado()
    bindir = os.path.dirname(viv)
    glbl = os.path.join(os.path.dirname(bindir), "data", "verilog", "src", "glbl.v")
    rng = np.random.default_rng(12)
    q = rng.integers(-128, 128, (37, 96)); x = rng.integers(-32768, 32768, 96)
    ok = True
    for i, cell, key, val in cells:
        i = int(i)
        log(f"  head engine instance {i} ({cell}):")
        if (key, val) != ("DONT_TOUCH", "1"):
            raise RuntimeError(f"head engine {cell} is not DONT_TOUCH in the routed design")
        netf = f"head_net{i}.v"
        net = open(os.path.join(out, netf)).read()
        mod = re.search(r"^module (\S*head_eng\S*)\s*\((.*?)\);", net, re.M | re.S)
        name, allports = mod.group(1), set(re.findall(r"\b(\w+)\b", mod.group(2)))
        ports = {p for p in allports if re.match(r"(s_axi|m_axi)_", p)}
        pwropt = sorted(p for p in allports if p.startswith("pwropt"))
        unknown = allports - ports - set(pwropt) - {"aclk", "aresetn", "go_in", "go_out"}
        if unknown:
            raise RuntimeError(f"routed head engine has ports the testbench does not know: {sorted(unknown)}")
        drivers = {}
        for pin, ref, init, c in pw.get(i, []):
            drivers.setdefault(pin, []).append((ref, init, c))
        for pn in pwropt:
            d = drivers.get(pn, [])
            if len(d) != 1 or d[0][0] != "FDSE" or d[0][1] != "1'b1" or not re.fullmatch(r"sys_i/rst_ps\w*/U0/SEQ/pr_reg", d[0][2]):
                raise RuntimeError(f"routed head engine input {pn} is driven by {d}: not the reset register the testbench models")
        work = os.path.join(out, "netsim", f"h{i}")
        for case, label, kw, want_all in (
                ("good", "routed netlist, random stalls on every channel, start all", dict(ctrl=2), True),
                ("plant", "routed netlist, PLANTED changed weight (row 22)",
                 dict(corrupt=(22, 40, 99 if q[22, 40] != 99 else -99)), False)):
            t0 = time.time()
            tbf, _ = head_sim.case(case, q, x, work=work, dut=name, ports=ports, pwropt=pwropt, **kw)
            txt = ""
            snap = f"snap_{case}"
            for cmd in ([os.path.join(bindir, "xvlog"), os.path.relpath(os.path.join(out, netf), work), tbf, glbl],
                        [os.path.join(bindir, "xelab"), "-L", "unisims_ver", "tb", "glbl", "-s", snap],
                        [os.path.join(bindir, "xsim"), snap, "-R"]):
                r = subprocess.run(cmd, cwd=work, env=vivado.vivado_env(), capture_output=True, text=True, timeout=1800)
                txt += r.stdout + r.stderr
                if r.returncode:
                    raise RuntimeError(f"{os.path.basename(cmd[0])} failed:\n{txt[-2500:]}")
            rows, info = head_sim.check(txt, q, x)
            if want_all:
                good = rows.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0 and info.get("YERR") == 0
            else:
                good = (not rows.all()) and info.get("bad_rows") == [22]
            log(f"  {'ok  ' if good else 'FAIL'}  {label}: {info} ({time.time() - t0:.0f} s)")
            ok &= good
    return ok


def source_hashes(files):
    import hashlib
    return {f: hashlib.sha256(open(os.path.join(OUT, f), "rb").read()).hexdigest() for f in files}


def build(after_vivado=False, bd_only=False):
    os.chdir(HERE)
    if E5:
        import eng_sim5
        gen, lat = eng_sim5.build_core()
    else:
        gen, lat = eng_sim.build_core()
    print("  converter checks on every input (conv_check) ...", flush=True)
    p = subprocess.run([sys.executable, "engine/conv_check.py"], capture_output=True, text=True)
    print("    " + "\n    ".join(l for l in p.stdout.splitlines() if l.strip().startswith(("ok", "FAIL", "CONVERTER"))), flush=True)
    if p.returncode:
        sys.exit("converter check FAILED: not building")
    sim = "engine/eng_sim5.py" if E5 else "engine/eng_sim.py"
    print(f"  RTL simulation checks ({os.path.basename(sim)}) ...", flush=True)
    p = subprocess.run([sys.executable, sim], capture_output=True, text=True)
    print("    " + "\n    ".join(l for l in p.stdout.splitlines() if l.strip().startswith(("ok", "FAIL", "ENGINE"))), flush=True)
    if p.returncode:
        sys.exit("engine simulation FAILED: not building")
    if E5:
        files = [vivado.rel(f, OUT) for f in ["engine/eng_shell5.v", eng_sim.CONV, "engine/eng_conv5.v", gen] + eng_sim.LIB]
    else:
        files = [vivado.rel(f, OUT) for f in ["engine/eng_shell.v", eng_sim.CONV, gen] + eng_sim.LIB]
    if HEAD:
        print("  output-layer engine: RTL simulation checks (head_sim) ...", flush=True)
        p = subprocess.run([sys.executable, "engine/head_sim.py"], capture_output=True, text=True)
        print("    " + "\n    ".join(l for l in p.stdout.splitlines() if l.strip().startswith(("ok", "FAIL", "HEAD"))), flush=True)
        if p.returncode:
            sys.exit("head engine simulation FAILED: not building")
        files.append(vivado.rel("engine/head_eng.v", OUT))
    if after_vivado:
        resume_check(files)
    else:
        vivado_build(files, lat, bd_only)
    post_vivado(lat)


def resume_check(files):
    """--after-vivado: reuse engine/out's routed design only if it was built from exactly today's sources."""
    if not os.path.exists(os.path.join(OUT, "sys_wrapper.bit")):
        sys.exit("--after-vivado: no Vivado result in engine/out")
    rec = os.path.join(OUT, "sources.json")
    if not os.path.exists(rec) or not os.path.exists(os.path.join(OUT, "pwropt.txt")):
        sys.exit("--after-vivado: this Vivado result is from an older build script: rebuild")
    if json.load(open(rec)) != source_hashes(files):
        sys.exit("--after-vivado: sources changed since the Vivado build: rebuild")
    print(f"  --after-vivado: reusing the routed design in {os.path.relpath(OUT, HERE)} (sources unchanged)", flush=True)


def vivado_build(files, lat, bd_only=False):
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    # pin pl_clk0 to its real 100 MHz (the MMCM output that clocks the engine is derived from it)
    open(os.path.join(OUT, "eng.xdc"), "w").write(        # pl_clk0 = 100 MHz; the MMCM output is derived from it
        "create_clock -period 10.000 -name clk_pl_0 "
        "[get_pins -hierarchical -filter {NAME =~ *PS8_i/PLCLK[0]}]\n")
    tcl = TCL.format(part=vivado.PART, files=" ".join("{" + f + "}" for f in files),
                     mhz=ENG_MHZ, hp=hp_ports_tcl(NENG), engines=engines_tcl(NENG, lat))
    if E5:
        old = "ORIG_REF_NAME == tern_eng || REF_NAME == tern_eng}"
        assert tcl.count(old) == 1
        tcl = tcl.replace(old, "ORIG_REF_NAME == tern_eng5 || REF_NAME == tern_eng5}")
    if bd_only:
        tcl = tcl[:tcl.index("#BDONLY")] + "puts BD_ONLY_DONE\n"
    open(os.path.join(OUT, "build.tcl"), "w").write(tcl)
    viv = vivado.find_vivado()
    if not viv:
        sys.exit("Vivado not found")
    t0 = time.time()
    print(f"  Vivado: block design ({NENG} engine{'s' if NENG > 1 else ''}) + synthesis + implementation + bitstream "
          f"at {ENG_MHZ} MHz -> {os.path.relpath(OUT, HERE)} ...", flush=True)
    p = subprocess.run([viv, "-mode", "batch", "-nojournal", "-log", "build.log", "-source", "build.tcl"],
                       cwd=OUT, env=vivado.vivado_env(), capture_output=True, text=True)
    if bd_only:
        ok = p.returncode == 0 and "BD_ONLY_DONE" in p.stdout
        print(f"  block design only: {'validated' if ok else 'FAILED'} ({time.time() - t0:.0f} s)")
        if not ok:
            sys.exit((p.stdout + p.stderr)[-3000:])
        for line in open(os.path.join(OUT, "addresses.txt")):
            print("   ", line.strip())
        sys.exit(0)
    if p.returncode != 0 or not os.path.exists(os.path.join(OUT, "sys_wrapper.bit")):
        sys.exit(f"Vivado build failed (code {p.returncode}) after {time.time() - t0:.0f} s:\n{(p.stdout + p.stderr)[-3000:]}")
    print(f"  Vivado build {time.time() - t0:.0f} s", flush=True)
    json.dump(source_hashes(files), open(os.path.join(OUT, "sources.json"), "w"), indent=1)


def post_vivado(lat):
    viv = vivado.find_vivado()
    for line in open(os.path.join(OUT, "addresses.txt")):
        print("   ", line.strip())
    worst = None
    for line in open(os.path.join(OUT, "clocks.txt")):
        print("   ", line.strip())
        m = re.search(r"slack (-?[\d.]+)", line)
        if m:
            worst = min(worst, float(m.group(1))) if worst is not None else float(m.group(1))
    per = re.findall(r"^ENGINE_CLOCK (\S+) \S+ period ([\d.]+)$", open(os.path.join(OUT, "clocks.txt")).read(), re.M)
    if len(per) != NENG or any(abs(float(p) - 1000 / ENG_MHZ) > 0.01 for _, p in per):
        sys.exit(f"the engine clocks were timed at {per} (ns), not {NENG} x {1000 / ENG_MHZ:.3f}: not packaging")
    if worst is None or worst < 0:
        sys.exit(f"timing FAILED (worst slack {worst} ns): not packaging this bitstream")
    if HEAD:
        hper = re.findall(r"^HEAD_CLOCK (\S+) \S+ period ([\d.]+)$", open(os.path.join(OUT, "clocks.txt")).read(), re.M)
        if len(hper) != NENG or any(abs(float(p) - 1000 / ENG_MHZ) > 0.01 for _, p in hper):
            sys.exit(f"the head engine clocks were timed at {hper} (ns), not {NENG} x {1000 / ENG_MHZ:.3f}: not packaging")
    if not netlist_check(OUT, lat, log=lambda m: print(m, flush=True)):
        sys.exit("routed netlist check FAILED: not packaging this bitstream")
    if HEAD and not netlist_check_heads(OUT, log=lambda m: print(m, flush=True)):
        sys.exit("routed head netlist check FAILED: not packaging this bitstream")
    bif = os.path.join(OUT, "bit.bif")
    open(bif, "w").write("all:\n{\n    [destination_device = pl] sys_wrapper.bit\n}\n")
    bindir = os.path.dirname(viv)
    r = subprocess.run([os.path.join(bindir, "bootgen"), "-image", "bit.bif", "-arch", "zynqmp", "-process_bitstream",
                        "bin", "-w", "on"], cwd=OUT, env=vivado.vivado_env(), capture_output=True, text=True)
    if r.returncode or not os.path.exists(os.path.join(OUT, "sys_wrapper.bit.bin")):
        sys.exit("bootgen failed:\n" + (r.stdout + r.stderr)[-1500:])
    pkg = os.path.join(OUT, "pkg")
    if os.path.exists(pkg):
        shutil.rmtree(pkg)
    appdir = os.path.join(pkg, APP)
    os.makedirs(appdir)
    shutil.copy(os.path.join(OUT, "sys_wrapper.bit.bin"), os.path.join(appdir, f"{APP}.bit.bin"))
    dtsi = os.path.join(OUT, f"{APP}.dtsi")
    open(dtsi, "w").write(DTSI.format(app=APP, hz=100_000_000))      # pl_clk0; the MMCM makes ENG_MHZ
    r = subprocess.run([os.path.join(bindir, "dtc"), "-@", "-O", "dtb", "-o", os.path.join(appdir, f"{APP}.dtbo"), dtsi],
                       env=vivado.vivado_env(), capture_output=True, text=True)
    if r.returncode:
        sys.exit("dtc failed:\n" + r.stderr[-1500:])
    json.dump({"shell_type": "XRT_FLAT", "num_slots": "1"}, open(os.path.join(appdir, "shell.json"), "w"))
    json.dump(dict(app=APP, engines=NENG, heads=NENG if HEAD else 0, mhz=ENG_MHZ, latency=lat, M=D.M5 if E5 else D.M,
                   L=D.L, W=D.WT, A=D.A, slack_ns=worst, eng5=E5, batch=D.B5 if E5 else 1,
                   built=time.strftime("%Y-%m-%d %H:%M"),
                   core=open("engine/core_5x16.tdl" if E5 else eng_sim.CORE_TDL).readline().strip()),
              open(os.path.join(pkg, "build.json"), "w"))
    for f in ("engine/eng_board.py", "engine/eng_data.py", "engine/data/l0_qproj.npz"):
        shutil.copy(f, pkg)
    open(os.path.join(pkg, "install.sh"), "w").write(INSTALL.format(app=APP))
    tgz = os.path.join(OUT, f"{APP}.tar.gz")
    with tarfile.open(tgz, "w:gz") as t:
        t.add(pkg, arcname=APP)
    print(f"  package: {os.path.relpath(tgz, HERE)}", flush=True)
    return tgz


if __name__ == "__main__":
    args = sys.argv[1:]
    head = "--head" in args
    if head:
        args.remove("--head")
    eng5 = "--eng5" in args
    if eng5:
        args.remove("--eng5")
    if "--engines" in args:
        k = args.index("--engines")
        if k + 1 >= len(args) or not args[k + 1].isdigit():
            sys.exit(__doc__)
        configure(int(args[k + 1]), head, eng5)
        del args[k:k + 2]
    elif head:
        sys.exit("--head needs --engines 4")
    flags = set(args)
    if not flags <= {"--board", "--board-only", "--after-vivado", "--bd-only"}:
        sys.exit(__doc__)
    if HEAD and flags & {"--board", "--board-only"}:
        sys.exit("--head: run the board with engine/run_model.py --head (the whole model), not run_eng")
    if "--board-only" not in flags:
        build(after_vivado="--after-vivado" in flags, bd_only="--bd-only" in flags)
    if flags & {"--board", "--board-only"}:
        import run_eng
        sys.exit(0 if run_eng.run(app=APP, out=OUT) else 1)
