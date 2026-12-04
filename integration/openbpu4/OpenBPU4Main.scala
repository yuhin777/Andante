package top

import chisel3.stage.{ChiselGeneratorAnnotation, ChiselStage}
import sim.SimTop

// Elaborate the normal system so the upstream cross-module wiring is resolved.
// The instruction testbench instantiates the emitted NutCore at its memory ports.
object OpenBPU4Main extends App {
  require(args.length == 2 && Set("baseline", "integrated").contains(args(0)))
  Settings.settings ++= Map("OpenBPU4" -> (args(0) == "integrated"),
    "OpenBPU4Trace" -> true, "EnableDebug" -> false)
  (new ChiselStage).execute(Array("--target-dir", args(1), "--output-file", "NutCore.v"),
    Seq(ChiselGeneratorAnnotation(() => new SimTop)))
}
