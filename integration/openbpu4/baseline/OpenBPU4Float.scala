package top

import chisel3._
import chisel3.util._
import chisel3.stage.ChiselStage
import nutcore.{FMA, FCOMP, FCONV, FDivSqrt}

// Instantiate only the NutCore scalar floating-point blocks. The eight-lane
// scheduler in SystemVerilog owns the active mask and writeback ordering.
class OpenBPU4Float extends Module {
  val io = IO(new Bundle {
    val valid = Input(Bool())
    val ready = Output(Bool())
    val unit = Input(UInt(2.W))
    val func = Input(UInt(7.W))
    val rm = Input(UInt(3.W))
    val a = Input(UInt(64.W))
    val b = Input(UInt(64.W))
    val c = Input(UInt(64.W))
    val done = Output(Bool())
    val result = Output(UInt(64.W))
    val flags = Output(UInt(5.W))
  })

  val mac = Module(new FMA)
  val div = Module(new FDivSqrt)
  val cmp = Module(new FCOMP)
  val cvt = Module(new FCONV)
  mac.access(io.valid && io.unit === 0.U, io.a, io.b, io.c, io.func)
  div.access(io.valid && io.unit === 1.U, io.a, io.b, io.func)
  cmp.access(io.valid && io.unit === 2.U, io.a, io.b, io.func)
  cvt.access(io.valid && io.unit === 3.U, io.a, io.b, io.func)
  mac.io.in.bits.rm := io.rm
  div.io.in.bits.rm := io.rm
  cmp.io.in.bits.rm := io.rm
  cvt.io.in.bits.rm := io.rm
  mac.io.flush := reset.asBool
  div.io.flush := reset.asBool
  cmp.io.flush := reset.asBool
  cvt.io.flush := reset.asBool
  mac.io.out.ready := true.B
  div.io.out.ready := true.B
  cmp.io.out.ready := true.B
  cvt.io.out.ready := true.B
  io.ready := VecInit(mac.io.in.ready, div.io.in.ready, cmp.io.in.ready, cvt.io.in.ready)(io.unit)
  io.done := VecInit(mac.io.out.valid, div.io.out.valid, cmp.io.out.valid, cvt.io.out.valid)(io.unit)
  io.result := VecInit(mac.io.out.bits.result, div.io.out.bits.result,
                       cmp.io.out.bits.result, cvt.io.out.bits.result)(io.unit)
  io.flags := VecInit(mac.io.out.bits.fflags, div.io.out.bits.fflags,
                      cmp.io.out.bits.fflags, cvt.io.out.bits.fflags)(io.unit)
}

object GenerateOpenBPU4Float extends App {
  require(args.length == 1)
  (new ChiselStage).emitVerilog(new OpenBPU4Float, Array("--target-dir", args(0)))
}
