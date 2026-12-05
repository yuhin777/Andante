set confirm off
set pagination off
set print thread-events off
set disable-randomization off
run
bt 12
python
import gdb

# The release build uses GCC 13 and libstdc++.

def map_items(value):
    impl = value["_M_t"]["_M_impl"]
    allocator = impl.type.fields()[0].type
    node_type = allocator.template_argument(0)
    pair_type = node_type.template_argument(0)
    nodes = [impl["_M_header"]["_M_parent"]]
    while nodes:
        pointer = nodes.pop()
        if int(pointer):
            node = pointer.cast(node_type.pointer()).dereference()
            pair = node["_M_storage"].address.cast(pair_type.pointer()).dereference()
            yield int(pair["first"]), pair["second"]
            nodes.extend([node["_M_left"],node["_M_right"]])

def element(vector, i):
    return vector["_M_impl"]["_M_start"][i]

frame = gdb.newest_frame()
while frame and not (frame.name() or "").startswith("barrier_set_t::"):
    frame = frame.older()
if not frame:
    raise gdb.GdbError("Expected a credit trace trap inside barrier_set_t")

barriers = frame.read_var("this").dereference()
def show_warps(barriers):
    core = barriers["m_shader"].dereference()
    gpu = core["m_gpu"].dereference()
    instructions = gpu["gpgpu_ctx"].dereference()["s_g_pc_to_insn"]
    scoreboard = core["m_scoreboard"].dereference()
    waiting = int(barriers["m_warp_at_barrier"]["_M_w"])
    print(f"SM={core['m_sid']} cycle={gpu['gpu_sim_cycle']} wait_mask={waiting:#x}")

    pending = {wid: dict(map_items(regs)) for wid, regs in
               map_items(core["m_ldst_unit"].dereference()["m_pending_writes"])}
    for wid in range(12):
        warp = element(core["m_warp"], wid).dereference()
        pc = int(warp["m_next_pc"])
        inst = element(instructions, pc)
        source = inst.dereference()["m_source"]["_M_dataplus"]["_M_p"].string() if int(inst) else ""
        regs = element(scoreboard["reg_table"], wid)["_M_t"]["_M_impl"]["_M_node_count"]
        stack = core["m_simt_stack"][wid].dereference()["m_stack"]
        start = stack["_M_impl"]["_M_start"]
        finish = stack["_M_impl"]["_M_finish"]
        active = 0
        if int(start["_M_cur"]) != int(finish["_M_cur"]):
            top = finish["_M_cur"] - 1
            if int(finish["_M_cur"]) == int(finish["_M_first"]):
                entry_size = top.type.target().sizeof
                top = (finish["_M_node"] - 1).dereference() + max(1, 512 // entry_size) - 1
            active = int(top.dereference()["m_active_mask"]["_M_w"])
        live = int(warp["m_active_threads"]["_M_w"])
        reason = element(barriers["m_warp_barrier_type"], wid) if waiting & (1 << wid) else "none"
        named = int(element(barriers["m_warp_named_barrier_id"], wid))
        replies = sum(int(n) for n in pending.get(wid, {}).values())
        print(f"warp={wid} next_pc={pc:#x} simt_active={active:#010x} live={live:#010x} "
              f"completed_lanes={warp['n_completed']} exited={warp['m_done_exit']} "
              f"core_wait={reason} named_id={named if named != 0xffffffff else '-'} "
              f"scoreboard_regs={regs} pending_load_reg_writes={replies} "
              f"stores={warp['m_stores_outstanding']} atomics={warp['m_n_atomic']} "
              f"membar={warp['m_membar']} ldgsts_wait={warp['m_waiting_ldgsts']} {source}")

gdb.set_convenience_variable("credit_wait_mask", barriers["m_warp_at_barrier"]["_M_w"].address)
gpu = barriers["m_shader"].dereference()["m_gpu"].dereference()
gdb.set_convenience_variable("credit_cycle", gpu["gpu_sim_cycle"].address)
show_warps(barriers)
end
define credit-warps
  python show_warps(barriers)
end
