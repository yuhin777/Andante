package radiance.tile

import chisel3._
import chisel3.util._
import freechips.rocketchip.diplomacy.IdRange
import freechips.rocketchip.tilelink._
import org.chipsalliance.cde.config.{Field, Parameters}
import org.chipsalliance.diplomacy.lazymodule._
import radiance.subsystem.RadianceSharedMemKey

case object AllegroLiteEnabled extends Field[Boolean](false)

class AllegroLiteMma extends BlackBox with HasBlackBoxResource {
  override def desiredName = "allegro_lite_bf16_mma"
  val io = IO(new Bundle {
    val clk = Input(Clock())
    val rst_n = Input(Bool())
    val cmd_valid = Input(Bool())
    val cmd_ready = Output(Bool())
    val cmd_a_addr, cmd_b_addr, cmd_d_addr = Input(UInt(32.W))
    val cmd_accumulate = Input(Bool())
    val done_valid = Output(Bool())
    val done_ready = Input(Bool())
    val mem_req_valid, mem_req_write = Output(Bool())
    val mem_req_ready = Input(Bool())
    val mem_req_addr, mem_req_wdata = Output(UInt(32.W))
    val mem_rsp_valid = Input(Bool())
    val mem_rsp_ready = Output(Bool())
    val mem_rsp_rdata = Input(UInt(32.W))
  })
  addResource("/vsrc/allegro_lite_sources.sv")
}

class AllegroLite(implicit p: Parameters) extends LazyModule {
  val smem = p(RadianceSharedMemKey).get
  require(smem.wordSize == 4 && smem.strideByWord && smem.filterAligned)

  private def master(name: String) = TLMasterPortParameters.v2(
    Seq(TLMasterParameters.v2(name = name, sourceId = IdRange(0, 1))))
  val reads = TLClientNode(Seq(master("allegro_lite_read")))
  val writes = TLClientNode(Seq(master("allegro_lite_write")))
  lazy val module = new AllegroLiteImp(this)
}

class AllegroLiteImp(outer: AllegroLite) extends LazyModuleImp(outer) {
  val cmd = IO(Flipped(Valid(UInt(32.W))))
  val busy = IO(Output(Bool()))
  val mma = Module(new AllegroLiteMma).io
  mma.clk := clock
  mma.rst_n := !reset.asBool

  // The CSR has no ready wire. Software serializes issuers and waits for busy=0
  // before GO. Capture all three offsets on GO so later SETs cannot change it.
  val a = RegInit(0.U(32.W))
  val b = RegInit(0.U(32.W))
  val d = RegInit(0.U(32.W))
  val offset = cmd.bits(31, 8)
  val addr = outer.smem.address.U(32.W) + offset
  val op = cmd.bits(4, 0)
  when (cmd.valid) {
    assert(op <= 3.U)
    when (op < 3.U) {
      val tileBytes = Mux(op === 2.U, 1024.U, 512.U)
      assert(offset(1, 0) === 0.U && offset +& tileBytes <= outer.smem.size.U)
    }
    switch(op) {
      is(0.U) { a := addr }
      is(1.U) { b := addr }
      is(2.U) { d := addr }
    }
  }

  class Command extends Bundle {
    val a, b, d = UInt(32.W)
    val accumulate = Bool()
  }
  val pending = Module(new Queue(new Command, 1))
  val go = cmd.valid && op === 3.U
  pending.io.enq.valid := go
  pending.io.enq.bits.a := a
  pending.io.enq.bits.b := b
  pending.io.enq.bits.d := d
  pending.io.enq.bits.accumulate := cmd.bits(8)
  assert(!go || pending.io.enq.ready)
  mma.cmd_valid := pending.io.deq.valid
  mma.cmd_a_addr := pending.io.deq.bits.a
  mma.cmd_b_addr := pending.io.deq.bits.b
  mma.cmd_d_addr := pending.io.deq.bits.d
  mma.cmd_accumulate := pending.io.deq.bits.accumulate
  pending.io.deq.ready := mma.cmd_ready

  // SMEM has dedicated Get and Put managers. There is at most one transaction
  // across both ports. The read crossbar has a D buffer to decouple the bank's
  // A-ready (which depends on D-ready) from the MMA's later response state.
  val (r, rEdge) = outer.reads.out.head
  val (w, wEdge) = outer.writes.out.head
  require(rEdge.manager.beatBytes == 4 && wEdge.manager.beatBytes == 4)
  val writePending = RegInit(false.B)
  val enable = !writePending
  val (getLegal, get) = rEdge.Get(0.U, mma.mem_req_addr, 2.U)
  val (putLegal, put) = wEdge.Put(0.U, mma.mem_req_addr, 2.U, mma.mem_req_wdata)
  r.a.valid := mma.mem_req_valid && enable && !mma.mem_req_write
  w.a.valid := mma.mem_req_valid && enable && mma.mem_req_write
  r.a.bits := get
  w.a.bits := put
  mma.mem_req_ready := enable && Mux(mma.mem_req_write, w.a.ready, r.a.ready)
  mma.mem_rsp_valid := r.d.valid
  mma.mem_rsp_rdata := r.d.bits.data
  r.d.ready := mma.mem_rsp_ready
  w.d.ready := true.B
  when (r.a.fire) { assert(getLegal) }
  when (w.a.fire) { assert(putLegal); writePending := true.B }
  when (r.d.fire) { assert(!r.d.bits.denied && !r.d.bits.corrupt) }
  when (w.d.fire) {
    assert(writePending && !w.d.bits.denied && !w.d.bits.corrupt)
    writePending := false.B
  }

  val executing = RegInit(false.B)
  mma.done_ready := !writePending
  when (pending.io.deq.fire) { executing := true.B }
  when (mma.done_valid && mma.done_ready) { executing := false.B }
  busy := go || pending.io.deq.valid || executing
}
