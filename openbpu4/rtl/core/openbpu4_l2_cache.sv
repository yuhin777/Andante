// Single-query cluster L2. The input arbitration and the registered
// lookup can advance together. Fills and AXI drains progress independently.
module openbpu4_l2_cache
  import openbpu4_pkg::*;
#(
  parameter int NUM_CORES = 4,
  parameter int L2_BYTES  = 262144,
  parameter bit ENABLE_FOLD = 1'b0,
  // Retain the cluster interface. The prototype always uses one address.
  parameter bit SHARE_LOOKUPS = 1'b0
) (
  input  logic                          clk,
  input  logic                          rst_n,
  input  logic                          launch_clear_i,
  input  logic                          abort_i,
  input  logic [63:0]                   data_buffer_i,
  input  logic [NUM_CORES-1:0]          fold_wr_valid,
  output logic [NUM_CORES-1:0]          fold_wr_ready, fold_wr_retire,
  input  l1d_l2_wr_req_t [NUM_CORES-1:0] fold_wr_req,
  input  logic [NUM_CORES-1:0]          idx_rd_req_valid,
  output logic [NUM_CORES-1:0]          idx_rd_req_ready,
  input  idx_l2_rd_req_t [NUM_CORES-1:0] idx_rd_req,
  output logic [NUM_CORES-1:0]          idx_rd_rsp_valid,
  input  logic [NUM_CORES-1:0]          idx_rd_rsp_ready,
  output idx_l2_rd_rsp_t [NUM_CORES-1:0] idx_rd_rsp,
  output logic [831:0]                  l2_idx_perf_o,
  input  logic [NUM_CORES-1:0]          tma_rd_req_valid,
  output logic [NUM_CORES-1:0]          tma_rd_req_ready,
  input  tma_l2_rd_req_t [NUM_CORES-1:0] tma_rd_req,
  output logic [NUM_CORES-1:0]          tma_rd_rsp_valid,
  input  logic [NUM_CORES-1:0]          tma_rd_rsp_ready,
  output tma_l2_rd_rsp_t [NUM_CORES-1:0] tma_rd_rsp,
  input  logic [NUM_CORES-1:0]          l1d_rd_req_valid,
  output logic [NUM_CORES-1:0]          l1d_rd_req_ready,
  input  l1d_l2_rd_req_t [NUM_CORES-1:0] l1d_rd_req,
  output logic [NUM_CORES-1:0]          l1d_rd_rsp_valid,
  input  logic [NUM_CORES-1:0]          l1d_rd_rsp_ready,
  output l1d_l2_rd_rsp_t [NUM_CORES-1:0] l1d_rd_rsp,
  input  logic [NUM_CORES-1:0]          l1d_wr_req_valid,
  output logic [NUM_CORES-1:0]          l1d_wr_req_ready,
  input  l1d_l2_wr_req_t [NUM_CORES-1:0] l1d_wr_req,
  output logic [NUM_CORES-1:0]          l2_core_wr_drained_o,
  output logic                          l2_drained_o,
  output logic [31:0]                   l2_hit_cnt_o,
  output logic [31:0]                   l2_miss_cnt_o,
  output logic [31:0]                   l2_tma_hit_cnt_o,
  output logic [31:0]                   l2_l1d_hit_cnt_o,
  output logic                          l2_axi_err_valid_o,
  output logic                          l2_axi_err_is_wr_o,
  output logic [63:0]                   l2_axi_err_addr_o,
  output logic           m_axi_arvalid,
  input  logic           m_axi_arready,
  output logic [3:0]     m_axi_arid,
  output logic [63:0]    m_axi_araddr,
  output logic [7:0]     m_axi_arlen,
  output logic [2:0]     m_axi_arsize,
  output logic [1:0]     m_axi_arburst,
  input  logic           m_axi_rvalid,
  output logic           m_axi_rready,
  input  logic [3:0]     m_axi_rid,
  input  logic [511:0]   m_axi_rdata,
  input  logic [1:0]     m_axi_rresp,
  input  logic           m_axi_rlast,
  output logic           m_axi_awvalid,
  input  logic           m_axi_awready,
  output logic [3:0]     m_axi_awid,
  output logic [63:0]    m_axi_awaddr,
  output logic [7:0]     m_axi_awlen,
  output logic [2:0]     m_axi_awsize,
  output logic [1:0]     m_axi_awburst,
  output logic           m_axi_wvalid,
  input  logic           m_axi_wready,
  output logic [511:0]   m_axi_wdata,
  output logic [63:0]    m_axi_wstrb,
  output logic           m_axi_wlast,
  input  logic           m_axi_bvalid,
  output logic           m_axi_bready,
  input  logic [3:0]     m_axi_bid,
  input  logic [1:0]     m_axi_bresp
);

  localparam int Sets = L2_BYTES / (4 * 64);
  localparam int SetW = $clog2(Sets);
  localparam int CoreW = NUM_CORES > 1 ? $clog2(NUM_CORES) : 1;
  localparam int Stride = ENABLE_FOLD ? 4 : 3;
  localparam int Ports = NUM_CORES * Stride;
  localparam logic [1:0] SrcL1d = 2'd0, SrcTma = 2'd1, SrcIdx = 2'd2;
  localparam int Probes = 1;
  localparam int PortW = $clog2(Ports);
  typedef logic [SetW-1:0] set_t;
  typedef logic [CoreW-1:0] core_t;
  typedef logic [PortW-1:0] port_t;
  typedef logic [NUM_CORES-1:0] cores_t;
  typedef logic [3:0] id_t;
  typedef struct packed {
    logic [1:0] src;
    logic [2:0] tag;
  } dest_t;
  typedef struct packed {
    logic [57:0] line;
    logic [1:0] way;
    core_t core;
    dest_t primary;
    dest_t [NUM_CORES-1:0] secondary;
  } miss_t;

  logic [Sets-1:0][3:0] valid_q;
  logic [Sets-1:0][2:0] plru_q;
  logic [3:0][57:SetW] tag_data_q;
  logic [3:0][511:0] way_rdata;

  // Separate control from the unreset payload memories. An installed line
  // can be evicted while its original data is still needed by a waiter.
  logic [15:0] live_q, ar_sent_q, returned_q, installed_q, primary_q;
  cores_t [15:0] secondary_q;
  miss_t miss_q [16];
  (* ram_style = "distributed" *) logic [511:0] returned_data [0:15];
  logic returned_data_we;
  logic [511:0] fill_rdata;
  set_t fill_set;
  id_t ar_rr_q, held_id_q, fill_rr_q, fill_id, free_id;
  logic ar_held_q, fill, install, fill_payload;
  logic [15:0] can_fill;
  logic take_primary;
  cores_t take_secondary;
  logic [NUM_CORES-1:0][2:0] reply_tma_tag, reply_idx_tag;
  cores_t idx_q, idx_sram_q, idx_space, enq_idx;
  logic [NUM_CORES-1:0][2:0] idx_tag_q;
  logic [NUM_CORES-1:0][511:0] idx_data_q;
  cores_t tma_q, l1d_q, tma_sram_q, l1d_sram_q, tma_space, l1d_space, enq_tma, enq_l1d;
  logic [1:0] hit_way_q;
  logic [NUM_CORES-1:0][2:0] tma_tag_q;
  logic [NUM_CORES-1:0][511:0] tma_data_q, l1d_data_q;

  logic [15:0] wr_live_q, aw_sent_q, w_sent_q;
  logic [15:0][57:0] wr_line_q;
  core_t [15:0] wr_core_q;
  logic [15:0] wr_fold_q;
  logic incoming_fold, retire_fold;
  l1d_l2_wr_req_t write_request;
  (* ram_style = "distributed" *) logic [575:0] wr_payload_mem [0:15];
  logic [575:0] wr_payload_rd;
  logic wr_payload_we;
  id_t wr_fifo [0:15];
  id_t head_q, next_q, wr_id, free_wr;
  logic [4:0] queued_q;
  logic [NUM_CORES-1:0][4:0] wr_pending_q;
  logic aw_fire, w_fire, pop, read_err, write_err;

  typedef struct packed {
    logic present, write;
    dest_t dest;
    core_t core;
    logic [57:0] line;
  } req_t;
  req_t requests [Ports];
  set_t [Probes-1:0] probe_set;
  logic [Probes-1:0][3:0] probe_valid;
  req_t incoming, grant;
  port_t read_rr_q, write_rr_q, picked, read_pick, write_pick;
  logic [Ports-1:0] readers, writers;
  req_t writer_req;
  logic prefer_write_q, pick_writer, collision;
  logic [3:0] hit;
  logic pending_q, hazard, has_miss, can_join, can_write;
  logic enabled, attempt, issue, accept, wr_accept, read_hit, alloc, join_miss;
  logic [511:0] cache_data_q;
  logic [63:0] cache_mask_q;
  id_t match_id;
  logic [1:0] way;
  set_t index;

  // Each tree bit points to the less recently used child.
  function automatic logic [1:0] victim(input logic [3:0] valid, input logic [2:0] tree);
    logic [1:0] choice;
    choice = {tree[2], tree[2] ? tree[1] : tree[0]};
    for (int i = 3; i >= 0; i--) begin
      if (!valid[i]) choice = 2'(i);
    end
    return choice;
  endfunction

  function automatic logic [2:0] touch(input logic [2:0] tree, input logic [1:0] choice);
    logic [2:0] next_tree;
    next_tree = tree;
    next_tree[2] = !choice[1];
    next_tree[choice[1] ? 1 : 0] = !choice[0];
    return next_tree;
  endfunction

  assign enabled = rst_n && !launch_clear_i && !abort_i;
  assign idx_rd_rsp_valid = idx_q & {NUM_CORES{enabled && ENABLE_FOLD}};
  assign idx_space = ~idx_q | idx_rd_rsp_ready;
  assign tma_rd_rsp_valid = tma_q & {NUM_CORES{enabled}};
  assign l1d_rd_rsp_valid = l1d_q & {NUM_CORES{enabled}};
  assign tma_space = ~tma_q | tma_rd_rsp_ready;
  assign l1d_space = ~l1d_q | l1d_rd_rsp_ready;

  function automatic logic has_space(input dest_t dest, input core_t core);
    case (dest.src)
      SrcL1d: return l1d_space[core];
      SrcTma: return tma_space[core];
      SrcIdx: return ENABLE_FOLD && idx_space[core];
      default: return 1'b0;
    endcase
  endfunction

  // A second waiter for the primary's port gets its own grant. Distinct
  // response registers can receive the same line on a single edge.
  always_comb begin
    can_fill = '0;
    free_id = '0;
    free_wr = '0;
    for (int m = 15; m >= 0; m--) begin
      if (!live_q[m]) free_id = id_t'(m);
      if (!wr_live_q[m]) free_wr = id_t'(m);
      if (live_q[m] && returned_q[m]) begin
        can_fill[m] = !installed_q[m] ||
          (primary_q[m] && has_space(miss_q[m].primary, miss_q[m].core));
        for (int c = 0; c < NUM_CORES; c++) begin
          if (secondary_q[m][c] && has_space(miss_q[m].secondary[c], core_t'(c)))
            can_fill[m] = 1'b1;
        end
      end
    end
    fill_id = '0;
    for (int i = 15; i >= 0; i--) begin
      if (can_fill[fill_rr_q + id_t'(i)]) fill_id = fill_rr_q + id_t'(i);
    end
    fill = enabled && |can_fill;
    // A fill and a new request cannot access the data array together.
    // Select the row and write payload once for every way. A late kill
    // suppresses the actual port enables without changing the payload.
    fill_payload = (|can_fill) && !installed_q[fill_id];
    install = enabled && fill_payload;
  end
  assign fill_set = set_t'(miss_q[fill_id].line);
  assign fill_rdata = returned_data[fill_id];

  // Ready transfers ownership to the registered slot. No live input
  // is needed for the older operation on the replacement edge.
  for (genvar c = 0; c < NUM_CORES; c++) begin : gen_ports
    localparam int Base = Stride*c;
    assign requests[Base] = {tma_rd_req_valid[c], 1'b0, SrcTma, tma_rd_req[c].burst_tag,
                             core_t'(c), tma_rd_req[c].line_addr};
    assign requests[Base+1] = {l1d_rd_req_valid[c], 1'b0, SrcL1d, 3'd0,
                               core_t'(c), l1d_rd_req[c].line_addr};
    assign requests[Base+2] = {l1d_wr_req_valid[c], 1'b1, SrcL1d, 3'd0,
                               core_t'(c), l1d_wr_req[c].line_addr};
    assign tma_rd_req_ready[c] = issue && picked == port_t'(Base);
    assign l1d_rd_req_ready[c] = issue && picked == port_t'(Base+1);
    assign l1d_wr_req_ready[c] = issue && picked == port_t'(Base+2);
    if (ENABLE_FOLD) begin : gen_idx_port
      // Inputs drain before export. One lookup position serves both phases.
      wire writer = fold_wr_valid[c];
      wire win = issue && picked == port_t'(Base+3);
      assign requests[Base+3] = {idx_rd_req_valid[c] || writer, writer, SrcIdx,
                                 idx_rd_req[c].burst_tag, core_t'(c),
                                 writer ? fold_wr_req[c].line_addr : idx_rd_req[c].line_addr};
      assign idx_rd_req_ready[c] = win && !writer;
      assign fold_wr_ready[c] = win && writer;
    end else begin : gen_no_idx_port
      assign idx_rd_req_ready[c] = 1'b0;
      assign fold_wr_ready[c] = 1'b0;
    end
  end
  for (genvar p = 0; p < Ports; p++) begin : gen_offer
    assign readers[p] = requests[p].present && !requests[p].write;
    assign writers[p] = requests[p].present && requests[p].write;
  end

  // A denied request retains its priority within its own class. Reads
  // can still run when every write ID is in use or a line is outstanding.
  function automatic port_t first_port(input logic [Ports-1:0] mask, input port_t start);
    port_t result;
    result = '0;
    for (int i = Ports - 1; i >= 0; i--) begin
      int p;
      p = int'(start) + i;
      if (p >= Ports) p = p - Ports;
      if (mask[p]) result = port_t'(p);
    end
    return result;
  endfunction
  assign read_pick = first_port(readers, read_rr_q);
  assign write_pick = first_port(writers, write_rr_q);
  assign writer_req = requests[write_pick];

  always_comb begin
    can_write = !(&wr_live_q);
    for (int m = 0; m < 16; m++) begin
      if ((wr_live_q[m] && wr_line_q[m] == writer_req.line) ||
          (live_q[m] && miss_q[m].line == writer_req.line)) can_write = 1'b0;
    end
  end

  // Reserve the write ID on admission. A matching retiring read may
  // create a miss on this edge. Leave the slot empty once, then check
  // the updated table. A stream of hot reads cannot take that turn.
  assign pick_writer = (|writers) && can_write && (prefer_write_q || !(|readers));
  assign collision = pick_writer && pending_q && !grant.write && grant.line == writer_req.line;
  assign picked = pick_writer ? write_pick : read_pick;
  assign incoming = requests[picked];
  // Once a writer has priority, a younger read cannot allocate to
  // its line again while the older miss or write drains. Never skip
  // over the selected reader or advance its cursor on such a stall.
  wire wait_for_write = prefer_write_q && (|writers) && requests[read_pick].line == writer_req.line;
  assign attempt = enabled && (!pending_q || accept) &&
                   (pick_writer || ((|readers) && !wait_for_write));
  assign issue = attempt && !collision;
  assign wr_accept = issue && incoming.write;
  assign incoming_fold = ENABLE_FOLD && incoming.dest.src == SrcIdx;
  assign write_request = incoming_fold ? fold_wr_req[incoming.core] : l1d_wr_req[incoming.core];

  // The FIFO owns externally visible writes immediately, even on abort.
  // This copy is exclusively for the following cache update. A fill can
  // occupy the bank for several cycles, so keep the entire masked payload.
  always_ff @(posedge clk) begin
    if (!enabled) begin
      pending_q <= 1'b0;
    end else if (!pending_q || accept) begin
      pending_q <= issue;
    end
    if (issue) grant <= incoming;
    if (wr_accept) begin
      cache_data_q <= write_request.wdata;
      cache_mask_q <= write_request.wstrb;
    end
  end

  // One synchronous row holds the four tags. The enabled read captures
  // the new owner's set on the same edge that the owner enters the slot.
  logic tag_re, tag_we_any, tag_deferred_q;
  logic [3:0] tag_write, tag_mask, tag_saved_mask_q, tag_patch_q, tag_patch_hit_q;
  logic [57:0] tag_saved_line_q, tag_update_line;
  logic [3:0][57:SetW] tag_wdata;
  set_t tag_addr;
  assign index = set_t'(grant.line);
  assign probe_set[0] = index;
  assign probe_valid[0] = valid_q[index];
  assign tag_re = issue;
  assign tag_we_any = enabled && !issue && (tag_deferred_q || install);
  assign tag_update_line = tag_deferred_q ? tag_saved_line_q : miss_q[fill_id].line;
  assign tag_addr = issue ? set_t'(incoming.line) : set_t'(tag_update_line);
  assign tag_mask = tag_deferred_q ? tag_saved_mask_q : tag_write;
  assign tag_wdata = {4{tag_update_line[57:SetW]}};

  // A fill can overlap admission only into an empty slot. Its tag is
  // immediately visible through this entry. With an occupied slot, the
  // next fill prevents admission and gives the port to the older update.
  // Abort freezes the cache image, including this entry, until clear.
  always_ff @(posedge clk) begin
    if (!rst_n || launch_clear_i) begin
      tag_deferred_q <= 1'b0;
    end else if (enabled) begin
      if (issue) tag_deferred_q <= tag_deferred_q || install;
      else tag_deferred_q <= tag_deferred_q && install;
    end
    if (install) begin
      tag_saved_line_q <= miss_q[fill_id].line;
      tag_saved_mask_q <= tag_write;
    end
  end

  // A disabled read retains the previous row. Track the most recent
  // write to each way of that row while the owner waits. A newer buffered
  // installation supersedes both the held row and these comparisons.
  for (genvar w = 0; w < 4; w++) begin : gen_compare
    wire update = tag_mask[w] && set_t'(tag_update_line) == index;
    wire same_tag = tag_update_line[57:SetW] == grant.line[57:SetW];
    wire row_hit = tag_patch_q[w] ? tag_patch_hit_q[w] :
                   tag_data_q[w] == grant.line[57:SetW];
    assign hit[w] = probe_valid[0][w] &&
                    (tag_deferred_q && update ? same_tag : row_hit);
    always_ff @(posedge clk) begin
      if (!enabled || issue) begin
        tag_patch_q[w] <= 1'b0;
      end else if (tag_we_any && update) begin
        tag_patch_q[w] <= 1'b1;
        tag_patch_hit_q[w] <= same_tag;
      end
    end
  end

  always_comb begin
    hazard = 1'b0;
    has_miss = 1'b0;
    match_id = '0;
    for (int m = 0; m < 16; m++) begin
      if (wr_live_q[m] && wr_line_q[m] == grant.line) hazard = 1'b1;
      if (live_q[m] && miss_q[m].line == grant.line) begin
        has_miss = 1'b1;
        match_id = id_t'(m);
      end
    end
    can_join = !returned_q[match_id] && !secondary_q[match_id][grant.core];
    way = victim(valid_q[index], plru_q[index]);
    for (int w = 0; w < 4; w++) begin
      if (hit[w]) way = 2'(w);
    end
    accept = pending_q && enabled && !fill;
    // A resident write has already claimed an ID. Its own write-table
    // entry cannot block the cache update. A younger read waits for B.
    if (!grant.write) begin
      accept &= !hazard;
      if (|hit) accept &= has_space(grant.dest, grant.core);
      else accept &= has_miss ? can_join : !(&live_q);
    end
    read_hit = accept && !grant.write && (|hit);
    alloc = accept && !grant.write && !read_hit && !has_miss;
    join_miss = accept && !grant.write && !read_hit && has_miss;
  end

  // Every reply is enqueued once. A stopped consumer can only pin its
  // own register and those MSHRs still waiting for that destination.
  always_comb begin
    take_primary = fill && primary_q[fill_id] &&
                   has_space(miss_q[fill_id].primary, miss_q[fill_id].core);
    for (int c = 0; c < NUM_CORES; c++) begin
      dest_t primary, secondary;
      logic to_primary, to_secondary;
      primary = miss_q[fill_id].primary;
      secondary = miss_q[fill_id].secondary[c];
      to_primary = take_primary && miss_q[fill_id].core == core_t'(c);
      to_secondary = fill && secondary_q[fill_id][c] && has_space(secondary, core_t'(c)) &&
                     !(to_primary && primary.src == secondary.src);
      take_secondary[c] = to_secondary;
      // Distinct ports can both take the returned data, with different tags.
      enq_tma[c] = (to_primary && primary.src == SrcTma) ||
                   (to_secondary && secondary.src == SrcTma);
      enq_idx[c] = ENABLE_FOLD && ((to_primary && primary.src == SrcIdx) ||
                                  (to_secondary && secondary.src == SrcIdx));
      enq_l1d[c] = (to_primary && primary.src == SrcL1d) ||
                   (to_secondary && secondary.src == SrcL1d);
      reply_tma_tag[c] = to_primary && primary.src == SrcTma ? primary.tag : secondary.tag;
      reply_idx_tag[c] = to_primary && primary.src == SrcIdx ? primary.tag : secondary.tag;
      if (read_hit && grant.core == core_t'(c)) begin
        enq_tma[c] = grant.dest.src == SrcTma;
        enq_idx[c] = ENABLE_FOLD && grant.dest.src == SrcIdx;
        enq_l1d[c] = grant.dest.src == SrcL1d;
        reply_tma_tag[c] = grant.dest.tag;
        reply_idx_tag[c] = grant.dest.tag;
      end
    end
  end

  for (genvar c = 0; c < NUM_CORES; c++) begin : gen_rsp_out
    assign idx_rd_rsp[c] = ENABLE_FOLD ?
      {idx_tag_q[c], idx_sram_q[c] ? way_rdata[hit_way_q] : idx_data_q[c], 1'b0} : '0;
    assign tma_rd_rsp[c] = {tma_tag_q[c], tma_sram_q[c] ? way_rdata[hit_way_q] : tma_data_q[c], 1'b0};
    assign l1d_rd_rsp[c] = {l1d_sram_q[c] ? way_rdata[hit_way_q] : l1d_data_q[c], 1'b0};
  end

  always_ff @(posedge clk) begin
    if (!enabled) begin
      idx_q <= '0;
      idx_sram_q <= '0;
      tma_q <= '0;
      l1d_q <= '0;
      tma_sram_q <= '0;
      l1d_sram_q <= '0;
      hit_way_q <= '0;
    end else begin
      idx_q <= (idx_q & ~idx_rd_rsp_ready) | enq_idx;
      tma_q <= (tma_q & ~tma_rd_rsp_ready) | enq_tma;
      l1d_q <= (l1d_q & ~l1d_rd_rsp_ready) | enq_l1d;
      if (read_hit) hit_way_q <= way;
      for (int c = 0; c < NUM_CORES; c++) begin
        if (enq_idx[c]) begin
          idx_tag_q[c] <= reply_idx_tag[c];
          idx_sram_q[c] <= read_hit;
          if (!read_hit) idx_data_q[c] <= fill_rdata;
        end else if (idx_q[c] && !idx_rd_rsp_ready[c] && idx_sram_q[c]) begin
          idx_data_q[c] <= way_rdata[hit_way_q];
          idx_sram_q[c] <= 1'b0;
        end else if (idx_rd_rsp_ready[c]) begin
          idx_sram_q[c] <= 1'b0;
        end

        if (enq_tma[c]) begin
          tma_tag_q[c] <= reply_tma_tag[c];
          tma_sram_q[c] <= read_hit;
          if (!read_hit) tma_data_q[c] <= fill_rdata;
        end else if (tma_q[c] && !tma_rd_rsp_ready[c] && tma_sram_q[c]) begin
          // Capture the synchronous BRAM read on the first stalled edge before a later hit overwrites it.
          tma_data_q[c] <= way_rdata[hit_way_q];
          tma_sram_q[c] <= 1'b0;
        end else if (tma_rd_rsp_ready[c]) begin
          tma_sram_q[c] <= 1'b0;
        end

        if (enq_l1d[c]) begin
          l1d_sram_q[c] <= read_hit;
          if (!read_hit) l1d_data_q[c] <= fill_rdata;
        end else if (l1d_q[c] && !l1d_rd_rsp_ready[c] && l1d_sram_q[c]) begin
          l1d_data_q[c] <= way_rdata[hit_way_q];
          l1d_sram_q[c] <= 1'b0;
        end else if (l1d_rd_rsp_ready[c]) begin
          l1d_sram_q[c] <= 1'b0;
        end
      end
    end
  end

  assign retire_fold = ENABLE_FOLD && wr_fold_q[m_axi_bid];

  // This array has a single address and four independent way enables.
  // Only validity is reset. No data initialization or payload reset.
  (* ram_style = "block" *) logic [3:0][57:SetW] tag_mem [0:Sets-1];
  always_ff @(posedge clk) begin
    if (tag_re) tag_data_q <= tag_mem[tag_addr];
    if (tag_we_any) begin
      for (int w = 0; w < 4; w++) begin
        if (tag_mask[w]) tag_mem[tag_addr][w] <= tag_wdata[w];
      end
    end
  end

  for (genvar w = 0; w < 4; w++) begin : gen_way
    (* ram_style = "block" *) logic [511:0] data_mem [0:Sets-1];
    logic [511:0] data_rdata_q;
    logic tag_we, way_install, way_wr_hit, data_re, data_we;
    set_t data_addr;
    logic [511:0] data_wdata;
    logic [63:0] data_wstrb;

    assign tag_we = install && (miss_q[fill_id].way == 2'(w));
    assign tag_write[w] = tag_we;
    assign way_rdata[w] = data_rdata_q;

    assign way_install = install && (miss_q[fill_id].way == 2'(w));
    assign way_wr_hit = accept && grant.write && hit[w];
    assign data_re = read_hit && hit[w];
    assign data_we = way_install || way_wr_hit;
    assign data_addr = fill_payload ? fill_set : index;
    assign data_wdata = fill_payload ? fill_rdata : cache_data_q;
    assign data_wstrb = fill_payload ? 64'hFFFF_FFFF_FFFF_FFFF : cache_mask_q;

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n) begin
      assert (!(data_re && data_we));
      if (!enabled) assert (!(data_re || data_we || tag_we));
      if (data_re || way_wr_hit) assert (!fill_payload && data_addr == index);
      if (way_install) assert (data_we && fill_payload && data_addr == fill_set);
    end
`endif

    always_ff @(posedge clk) begin
      if (data_re) data_rdata_q <= data_mem[data_addr];
      if (data_we) begin
        for (int b = 0; b < 64; b++) begin
          if (data_wstrb[b]) data_mem[data_addr][8*b +: 8] <= data_wdata[8*b +: 8];
        end
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || launch_clear_i) begin
      valid_q <= '0;
      plru_q <= '0;
      read_rr_q <= '0;
      write_rr_q <= '0;
      prefer_write_q <= 1'b0;
      fill_rr_q <= '0;
      l2_hit_cnt_o <= '0;
      l2_miss_cnt_o <= '0;
      l2_tma_hit_cnt_o <= '0;
      l2_l1d_hit_cnt_o <= '0;
    end else begin
      if (fill) fill_rr_q <= fill_id + 4'd1;
      if (issue) begin
        prefer_write_q <= !incoming.write;
        if (incoming.write)
          write_rr_q <= picked == port_t'(Ports-1) ? '0 : picked + 1'b1;
        else
          read_rr_q <= picked == port_t'(Ports-1) ? '0 : picked + 1'b1;
      end
      if (install) begin
        valid_q[set_t'(miss_q[fill_id].line)][miss_q[fill_id].way] <= 1'b1;
        plru_q[set_t'(miss_q[fill_id].line)] <=
            touch(plru_q[set_t'(miss_q[fill_id].line)], miss_q[fill_id].way);
      end else if (read_hit) begin
        plru_q[index] <= touch(plru_q[index], way);
        l2_hit_cnt_o <= l2_hit_cnt_o + 32'd1;
        if (grant.dest.src == SrcTma) l2_tma_hit_cnt_o <= l2_tma_hit_cnt_o + 32'd1;
        if (grant.dest.src == SrcL1d) l2_l1d_hit_cnt_o <= l2_l1d_hit_cnt_o + 32'd1;
      end
      if (alloc) l2_miss_cnt_o <= l2_miss_cnt_o + 32'd1;
    end
  end

  if (ENABLE_FOLD) begin : gen_perf
    logic [2:0][63:0] hits_q, misses_q, joins_q;
    logic [63:0] installs_q, extra_grants_q, rd_bytes_q, wr_bytes_q;
    assign l2_idx_perf_o = {hits_q[0], hits_q[1], hits_q[2],
                            misses_q[0], misses_q[1], misses_q[2],
                            joins_q[0], joins_q[1], joins_q[2],
                            installs_q, extra_grants_q, rd_bytes_q, wr_bytes_q};
    always_ff @(posedge clk) begin
      if (!rst_n || launch_clear_i) begin
        hits_q <= '0;
        misses_q <= '0;
        joins_q <= '0;
        installs_q <= '0;
        extra_grants_q <= '0;
        rd_bytes_q <= '0;
        wr_bytes_q <= '0;
      end else begin
        for (int src = 0; src < 3; src++) begin
          if (grant.dest.src == 2'(src)) begin
            if (read_hit) hits_q[src] <= hits_q[src] + 64'd1;
            if (alloc) misses_q[src] <= misses_q[src] + 64'd1;
            if (join_miss) joins_q[src] <= joins_q[src] + 64'd1;
          end
        end
        if (install) installs_q <= installs_q + 64'd1;
        if (fill && !install) extra_grants_q <= extra_grants_q + 64'd1;
        // Accepted bus beats, including errors and split writes draining after abort.
        if (m_axi_rvalid && m_axi_rready) rd_bytes_q <= rd_bytes_q + 64'd64;
        if (w_fire) wr_bytes_q <= wr_bytes_q + 64'd64;
      end
    end
  end else begin : gen_no_perf
    assign l2_idx_perf_o = '0;
  end

  // AXI issue is deliberately independent of enabled. Abort cancels internal
  // delivery, while every accepted miss and split write still drains to DDR.
  always_comb begin
    m_axi_arid = '0;
    for (int i = 15; i >= 0; i--) begin
      id_t id;
      id = ar_rr_q + id_t'(i);
      if (live_q[id] && !ar_sent_q[id]) m_axi_arid = id;
    end
    if (ar_held_q) m_axi_arid = held_id_q;
  end
  assign m_axi_arvalid = |(live_q & ~ar_sent_q);
  assign m_axi_araddr = data_buffer_i + ({miss_q[m_axi_arid].line, 6'b0} - DdrBase);
  assign m_axi_arlen = 8'd0;
  assign m_axi_arsize = 3'd6;
  assign m_axi_arburst = 2'd1;
  assign m_axi_rready = 1'b1;

  always_ff @(posedge clk) begin
    if (!rst_n || launch_clear_i) begin
      live_q <= '0;
      ar_sent_q <= '0;
      returned_q <= '0;
      installed_q <= '0;
      primary_q <= '0;
      secondary_q <= '0;
      ar_rr_q <= '0;
      ar_held_q <= 1'b0;
    end else begin
      ar_held_q <= m_axi_arvalid && !m_axi_arready;
      if (m_axi_arvalid && !m_axi_arready) held_id_q <= m_axi_arid;
      if (m_axi_arvalid && m_axi_arready) begin
        ar_sent_q[m_axi_arid] <= 1'b1;
        ar_rr_q <= m_axi_arid + 4'd1;
      end

      if (abort_i) begin
        for (int m = 0; m < 16; m++) begin
          if (returned_q[m] || (m_axi_rvalid && m_axi_rid == id_t'(m))) live_q[m] <= 1'b0;
        end
        primary_q <= '0;
        secondary_q <= '0;
      end else begin
        if (alloc) begin
          live_q[free_id] <= 1'b1;
          ar_sent_q[free_id] <= 1'b0;
          returned_q[free_id] <= 1'b0;
          installed_q[free_id] <= 1'b0;
          primary_q[free_id] <= 1'b1;
          secondary_q[free_id] <= '0;
          miss_q[free_id].line <= grant.line;
          miss_q[free_id].way <= way;
          miss_q[free_id].core <= grant.core;
          miss_q[free_id].primary <= grant.dest;
        end
        if (join_miss) begin
          secondary_q[match_id][grant.core] <= 1'b1;
          miss_q[match_id].secondary[grant.core] <= grant.dest;
        end
        if (m_axi_rvalid) begin
          returned_q[m_axi_rid] <= 1'b1;
        end
        if (fill) begin
          installed_q[fill_id] <= 1'b1;
          primary_q[fill_id] <= primary_q[fill_id] && !take_primary;
          secondary_q[fill_id] <= secondary_q[fill_id] & ~take_secondary;
          if ((!primary_q[fill_id] || take_primary) &&
              !(|(secondary_q[fill_id] & ~take_secondary))) live_q[fill_id] <= 1'b0;
        end
      end
    end
  end

  assign returned_data_we = rst_n && !launch_clear_i && !abort_i && m_axi_rvalid;
  always_ff @(posedge clk) begin
    if (returned_data_we) returned_data[m_axi_rid] <= m_axi_rdata;
  end

  // AW and W are two independent obligations for the same FIFO head. An
  // early W consumes its beat exactly once, even when AW stalls into abort.
  assign wr_id = wr_fifo[head_q];
  assign wr_payload_rd = wr_payload_mem[wr_id];
  assign m_axi_awid = wr_id;
  assign m_axi_awvalid = queued_q != 0 && !aw_sent_q[wr_id];
  assign m_axi_awaddr = data_buffer_i + ({wr_line_q[wr_id], 6'b0} - DdrBase);
  assign m_axi_awlen = 8'd0;
  assign m_axi_awsize = 3'd6;
  assign m_axi_awburst = 2'd1;
  assign m_axi_wvalid = queued_q != 0 && !w_sent_q[wr_id];
  assign m_axi_wdata = wr_payload_rd[575:64];
  assign m_axi_wstrb = wr_payload_rd[63:0];
  assign m_axi_wlast = 1'b1;
  assign m_axi_bready = 1'b1;
  assign aw_fire = m_axi_awvalid && m_axi_awready;
  assign w_fire = m_axi_wvalid && m_axi_wready;
  assign pop = queued_q != 0 && (aw_sent_q[wr_id] || aw_fire) && (w_sent_q[wr_id] || w_fire);

  assign wr_payload_we = rst_n && !launch_clear_i && wr_accept;
  always_ff @(posedge clk) begin
    if (wr_payload_we) begin
      wr_payload_mem[free_wr] <= {write_request.wdata, write_request.wstrb};
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || launch_clear_i) begin
      wr_live_q <= '0;
      aw_sent_q <= '0;
      w_sent_q <= '0;
      queued_q <= '0;
      wr_pending_q <= '0;
      head_q <= '0;
      next_q <= '0;
    end else begin
      if (wr_accept) begin
        wr_line_q[free_wr] <= incoming.line;
        wr_core_q[free_wr] <= incoming.core;
        wr_fold_q[free_wr] <= incoming_fold;
        wr_live_q[free_wr] <= 1'b1;
        aw_sent_q[free_wr] <= 1'b0;
        w_sent_q[free_wr] <= 1'b0;
        wr_fifo[next_q] <= free_wr;
        next_q <= next_q + 4'd1;
      end
      if (aw_fire) aw_sent_q[wr_id] <= 1'b1;
      if (w_fire) w_sent_q[wr_id] <= 1'b1;
      if (pop) head_q <= head_q + 4'd1;
      queued_q <= queued_q + 5'(wr_accept) - 5'(pop);
      if (m_axi_bvalid) wr_live_q[m_axi_bid] <= 1'b0;
      for (int c = 0; c < NUM_CORES; c++) begin
        wr_pending_q[c] <= wr_pending_q[c] + 5'(wr_accept && !incoming_fold && incoming.core == core_t'(c))
                           - 5'(m_axi_bvalid && !retire_fold && wr_core_q[m_axi_bid] == core_t'(c));
      end
    end
  end

  for (genvar c = 0; c < NUM_CORES; c++) begin : gen_drain
    assign fold_wr_retire[c] = enabled && m_axi_bvalid && !write_err && retire_fold &&
                               wr_core_q[m_axi_bid] == core_t'(c);
    wire updating = pending_q && grant.write && grant.dest.src == SrcL1d && grant.core == core_t'(c);
    assign l2_core_wr_drained_o[c] = wr_pending_q[c] == 0 && !updating;
  end
  assign l2_drained_o = !pending_q && !(|live_q) && !(|wr_live_q) && !ar_held_q && queued_q == 0 &&
                        !(|tma_q) && !(|l1d_q) && !(|idx_q) && (&l2_core_wr_drained_o);
  assign read_err = m_axi_rvalid && m_axi_rresp != 2'b00;
  assign write_err = m_axi_bvalid && m_axi_bresp != 2'b00;
  assign l2_axi_err_valid_o = read_err || write_err;
  assign l2_axi_err_is_wr_o = !read_err && write_err;
  assign l2_axi_err_addr_o = read_err ? {miss_q[m_axi_rid].line, 6'b0}
                                      : {wr_line_q[m_axi_bid], 6'b0};

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!enabled)
      pending_q && !accept |=> pending_q && $stable(grant));
  assert property (@(posedge clk) disable iff (!enabled)
      pending_q && grant.write && !accept |=> $stable({cache_data_q, cache_mask_q}));
  assert property (@(posedge clk) disable iff (!enabled)
      issue |=> pending_q && grant == $past(incoming));
  initial assert ($bits(dest_t) == 5 && Ports == (ENABLE_FOLD ? 4 : 3) * NUM_CORES);
  for (genvar c = 0; c < NUM_CORES; c++) begin : gen_idx_checks
    assert property (@(posedge clk) disable iff (!enabled)
                     idx_rd_rsp_valid[c] && !idx_rd_rsp_ready[c] |=>
                     idx_rd_rsp_valid[c] && $stable(idx_rd_rsp[c]));
    assert property (@(posedge clk) disable iff (!enabled)
                     idx_rd_req_ready[c] |-> ENABLE_FOLD && !idx_rd_req[c].burst_tag[2]);
    assert property (@(posedge clk) disable iff (!enabled)
                     take_primary && miss_q[fill_id].core == core_t'(c) && take_secondary[c] |->
                     miss_q[fill_id].primary.src != miss_q[fill_id].secondary[c].src);
  end
  assert property (@(posedge clk) disable iff (!rst_n)
      m_axi_arvalid && !m_axi_arready |=> m_axi_arvalid && $stable({m_axi_arid, m_axi_araddr}));
  assert property (@(posedge clk) disable iff (!rst_n)
      m_axi_awvalid && !m_axi_awready |=> m_axi_awvalid && $stable({m_axi_awid, m_axi_awaddr}));
  assert property (@(posedge clk) disable iff (!rst_n)
      m_axi_wvalid && !m_axi_wready |=> m_axi_wvalid && $stable({m_axi_wdata, m_axi_wstrb}));
  assert property (@(posedge clk) disable iff (!rst_n)
      launch_clear_i |=> valid_q == '0 && l2_hit_cnt_o == 0 && l2_miss_cnt_o == 0);
  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert (!(tag_re && tag_we_any));
      assert (!(issue && install && tag_deferred_q));
      if (tag_deferred_q && !pending_q) assert (!(|(live_q & returned_q)));
      if (tag_we_any) assert ($onehot(tag_mask));
      if (!enabled) assert (!tag_re && !tag_we_any);
      if (pending_q) assert (grant.present);
      if (accept) assert (!fill && $onehot0(hit));
      if (issue) assert ((!pending_q || accept) && incoming.present);
      if (wr_accept) assert (can_write && wr_payload_we);
      if (alloc && wr_accept) assert (grant.line != incoming.line);
      if (m_axi_rvalid) assert (live_q[m_axi_rid] && ar_sent_q[m_axi_rid] &&
                               !returned_q[m_axi_rid] && m_axi_rlast);
      if (m_axi_bvalid) assert (wr_live_q[m_axi_bid] && aw_sent_q[m_axi_bid] && w_sent_q[m_axi_bid]);
      if (abort_i) assert (!issue && !accept && !fill && !(|l1d_rd_rsp_valid) && !(|tma_rd_rsp_valid) &&
                           !(|idx_rd_rsp_valid) && !(|idx_rd_req_ready));
      if (launch_clear_i) assert (l2_drained_o && !abort_i);
      for (int c = 0; c < NUM_CORES; c++) begin
        logic [4:0] pending;
        pending = '0;
        for (int m = 0; m < 16; m++) begin
          pending += 5'(wr_live_q[m] && !wr_fold_q[m] && wr_core_q[m] == core_t'(c));
        end
        assert (pending == wr_pending_q[c]);
        if (ENABLE_FOLD) assert (!(idx_rd_req_valid[c] && fold_wr_valid[c]));
      end
      // Check the retiring read and the incoming write independently.
      if (wr_accept) begin
        for (int i = 0; i < 16; i++) begin
          assert (!live_q[i] || miss_q[i].line != incoming.line);
          assert (!wr_live_q[i] || wr_line_q[i] != incoming.line);
        end
      end
      if (alloc) begin
        for (int i = 0; i < 16; i++) begin
          assert (!live_q[i] || miss_q[i].line != grant.line);
          assert (!wr_live_q[i] || wr_line_q[i] != grant.line);
        end
      end
    end
  end
`endif
endmodule
