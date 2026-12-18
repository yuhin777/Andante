// Each bank holds two rows of ranks and IDs in separate 1RW arrays.
// All records of a group retire before the boundary check.
module openbpu4_fold_select (
  input  logic clk, rst_n, clear_i, start_i,
  input  logic k2048_i, two_rows_i, empty_i,
  input  logic more_i, slot_ready_i,
  output logic group_start_o, input_wait_o, merge_o, fp4_owned_o,
  input  logic group_done_i, rank_valid_i, rank_row_i,
  input  logic [18:0] rank_id_i,
  input  logic [31:0] rank_i,
  output logic word_valid_o, word_last_o,
  output logic [31:0] word_o,
  input  logic word_ready_i
);
  typedef enum logic [2:0] {
    IDLE, BOUNDARY, APPEND, SPLIT, DECIDE, COPY_RD, COPY_WR, EXPORT_IDS
  } state_t;
  state_t state_q;
  logic [11:0] k_q;
  logic two_rows_q;
  logic [1:0][11:0] count_q;
  logic [1:0][31:0] cutoff_q;

  // During seeding the minimum is updated after each append but is used
  // for filtering only once there are k records. Larger IDs win ties.
  logic seed, append;
  logic [1:0] needs_merge;
  logic [11:0] threshold;
  assign seed = count_q[rank_row_i] < k_q;
  assign append = state_q == APPEND && rank_valid_i &&
                  (seed || rank_i >= cutoff_q[rank_row_i]);
  assign threshold = more_i ? k_q + 12'd496 : k_q;
  for (genvar r = 0; r < 2; r++) begin : g_threshold
    assign needs_merge[r] = count_q[r] > threshold;
  end

  // The no-merge boundary can launch the next group on this very edge.
  assign group_start_o = state_q == BOUNDARY && more_i && !(|needs_merge) && slot_ready_i;
  // Claim FP4 after the launch edge through the last rank, including masked slots.
  assign fp4_owned_o = state_q == APPEND;
  assign input_wait_o = state_q == BOUNDARY && more_i && !(|needs_merge) && !slot_ready_i;
  assign merge_o = state_q == SPLIT || state_q == DECIDE ||
                   state_q == COPY_RD || state_q == COPY_WR;

  logic row_q;
  logic [11:0] n, need_q, skip_q, ones_q;
  logic [4:0] bit_q;
  logic [8:0] split_q, split_limit, split_addr_q;
  logic split, choose_high, branch_q;
  logic [2:0] split_valid_q, split_last_q;
  logic [3:0] pop_q;
  logic [11:0] src_q, dst_q;
  logic [50:0] src_record;
  logic tie, discard, keep, last_src, begin_merge, merge_row;
  assign n = count_q[row_q];
  assign split_limit = n[11:3] + 9'(|n[2:0]);
  assign split = state_q == SPLIT && split_q < split_limit;
  assign choose_high = ones_q >= need_q;
  assign tie = src_record[50:19] == cutoff_q[row_q];
  assign discard = tie && skip_q != 0;
  assign keep = src_record[50:19] > cutoff_q[row_q] || (tie && !discard);
  assign last_src = src_q + 12'd1 == n;

  // Start the second merge immediately after the last copy of row 0.
  assign begin_merge = (state_q == BOUNDARY && |needs_merge) ||
                       (state_q == COPY_WR && last_src && !row_q && needs_merge[1]);
  assign merge_row = state_q == COPY_WR || !needs_merge[0];

  // Export has one elastic stage. A blocked word owns the selected bank's
  // read register. Padding uses the same stage with the RAM disabled.
  logic export_issue, export_live, last_in_row, last_word, word_live_q;
  logic [2:0] word_bank_q;
  assign export_issue = state_q == EXPORT_IDS && (!word_valid_o || word_ready_i);
  assign export_live = src_q < n;
  assign last_in_row = src_q + 12'd1 == k_q;
  assign last_word = last_in_row && (row_q || !two_rows_q);

  logic read_bank, write_bank, bank_row;
  logic [11:0] bank_index;
  logic [9:0] bank_addr;
  logic [50:0] write_data;
  logic [7:0][31:0] rank_data, copy_rank;
  logic [7:0][18:0] id_data;
  assign read_bank = split || state_q == COPY_RD || (export_issue && export_live);
  assign write_bank = append || (state_q == COPY_WR && keep);
  assign bank_row = append ? rank_row_i : row_q;
  always_comb begin
    bank_index = src_q;
    if (append) bank_index = count_q[rank_row_i];
    else if (split) bank_index = {split_q, 3'b000};
    else if (state_q == COPY_WR) bank_index = dst_q;
  end
  assign bank_addr = (bank_row ? 10'd320 : 10'd0) + {1'b0, bank_index[11:3]};
  assign write_data = append ? {rank_i, rank_id_i} : src_record;

  // A split reads eight ranks, each selecting its bit locally. Seed bit 31
  // from the occupied prefix so stale masks and unused tail cells cannot vote.
  logic [15:0] masks [320];
  logic [15:0] masks_q;
  logic [7:0] active, high, high_q;
  always_comb begin
    active = branch_q ? masks_q[15:8] : masks_q[7:0];
    if (bit_q == 5'd31)
      for (int i = 0; i < 8; i++) active[i] = {split_addr_q, 3'(i)} < n;
  end
  for (genvar lane = 0; lane < 8; lane++) begin : g_bank
    wire selected = bank_index[2:0] == 3'(lane);
    wire wr = write_bank && selected;
    wire rank_re = split || (state_q == COPY_RD && selected);
    wire id_re = read_bank && !split && selected;
    (* ram_style = "block" *) logic [31:0] ranks [640];
    (* ram_style = "block" *) logic [18:0] ids [640];
    always_ff @(posedge clk) begin
      if (wr) ranks[bank_addr] <= write_data[50:19];
      else if (rank_re) rank_data[lane] <= ranks[bank_addr];
      if (wr) ids[bank_addr] <= write_data[18:0];
      else if (id_re) id_data[lane] <= ids[bank_addr];
    end
    assign high[lane] = active[lane] && rank_data[lane][bit_q];
    // Keep the wide copy path quiet during the 32 rank-only passes.
    assign copy_rank[lane] = state_q == COPY_WR ? rank_data[lane] : 32'd0;
`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n && !clear_i) begin
      assert (!(wr && (rank_re || id_re)));
      if (split) assert (rank_re && !id_re);
      if (state_q == EXPORT_IDS)
        assert (!rank_re && id_re == (export_issue && export_live && selected));
      if (state_q == COPY_RD) assert (rank_re == selected && id_re == selected);
    end
`endif
  end
  assign src_record = {copy_rank[src_q[2:0]], id_data[src_q[2:0]]};
  assign word_o = word_live_q ? {13'b0, id_data[word_bank_q]} : 32'hffff_ffff;

  // Split at e. At e+1 save both masks and register the high branch.
  // At e+2 count its bits, at e+3 add that count, at last e+4 decide.
  always_ff @(posedge clk) begin
    if (split) begin
      masks_q <= masks[split_q];
      split_addr_q <= split_q;
    end
    if (split_valid_q[0]) begin
      masks[split_addr_q] <= {high, active ^ high};
      high_q <= high;
    end
    if (split_valid_q[1]) pop_q <= 4'($countones(high_q));
    if (!rst_n || clear_i || start_i) begin
      split_valid_q <= '0;
      split_last_q <= '0;
    end else begin
      split_valid_q <= {split_valid_q[1:0], split};
      split_last_q <= {split_last_q[1:0], split && split_q + 9'd1 == split_limit};
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || clear_i || start_i) begin
      word_valid_o <= 1'b0;
      word_last_o <= 1'b0;
    end else if (export_issue) begin
      word_valid_o <= 1'b1;
      word_live_q <= export_live;
      word_bank_q <= src_q[2:0];
      word_last_o <= last_word;
    end else if (word_ready_i) begin
      word_valid_o <= 1'b0;
      word_last_o <= 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || clear_i) begin
      state_q <= IDLE;
      count_q <= '0;
    end else if (start_i) begin
      state_q <= empty_i ? EXPORT_IDS : BOUNDARY;
      count_q <= '0;
      cutoff_q <= '1;
      k_q <= k2048_i ? 12'd2048 : 12'd512;
      two_rows_q <= two_rows_i;
      row_q <= 1'b0;
      src_q <= '0;
    end else begin
      case (state_q)
        BOUNDARY: begin
          if (group_start_o) state_q <= APPEND;
          else if (!more_i && !(|needs_merge)) begin
            state_q <= EXPORT_IDS;
            row_q <= 1'b0;
            src_q <= '0;
          end
        end
        APPEND: begin
          if (append) begin
            count_q[rank_row_i] <= count_q[rank_row_i] + 12'd1;
            if (seed && rank_i < cutoff_q[rank_row_i]) cutoff_q[rank_row_i] <= rank_i;
          end
          if (group_done_i) state_q <= BOUNDARY;
        end
        SPLIT: begin
          if (split) split_q <= split_q + 9'd1;
          if (split_valid_q[2]) ones_q <= ones_q + {8'b0, pop_q};
          if (split_last_q[2]) state_q <= DECIDE;
        end
        DECIDE: begin
          branch_q <= choose_high;
          cutoff_q[row_q][bit_q] <= choose_high;
          if (choose_high) skip_q <= ones_q - need_q;
          else need_q <= need_q - ones_q;
          if (bit_q == 0) begin
            state_q <= COPY_RD;
            src_q <= '0;
            dst_q <= '0;
          end else begin
            state_q <= SPLIT;
            bit_q <= bit_q - 5'd1;
            split_q <= '0;
            ones_q <= '0;
          end
        end
        COPY_RD: state_q <= COPY_WR;
        COPY_WR: begin
          if (discard) skip_q <= skip_q - 12'd1;
          if (keep) dst_q <= dst_q + 12'd1;
          if (last_src) begin
            count_q[row_q] <= k_q;
            row_q <= 1'b0;
            src_q <= '0;
            state_q <= more_i ? BOUNDARY : EXPORT_IDS;
          end else begin
            state_q <= COPY_RD;
            src_q <= src_q + 12'd1;
          end
        end
        EXPORT_IDS: if (export_issue) begin
          if (last_word) state_q <= IDLE;
          else if (last_in_row) begin
            row_q <= 1'b1;
            src_q <= '0;
          end else src_q <= src_q + 12'd1;
        end
        default: state_q <= IDLE;
      endcase
      if (begin_merge) begin
        state_q <= SPLIT;
        row_q <= merge_row;
        bit_q <= 5'd31;
        split_q <= '0;
        ones_q <= '0;
        need_q <= k_q;
        skip_q <= count_q[merge_row] - k_q;
      end
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && !clear_i && !start_i) begin
    if (rank_valid_i || group_done_i) assert (state_q == APPEND);
    if (state_q == APPEND || group_start_o) begin
      assert (count_q[0] <= k_q + 12'd512 && count_q[1] <= k_q + 12'd512);
      if (group_start_o) assert (!(|needs_merge));
    end
    if (write_bank || read_bank) assert (bank_addr < 10'd640 && !(write_bank && read_bank));
    if (split && split_valid_q[0]) assert (split_q != split_addr_q);
    if (state_q == COPY_WR) begin
      assert (dst_q <= src_q);
      if (last_src) assert (dst_q + 12'(keep) == k_q && skip_q == 12'(discard));
    end
  end
`endif
endmodule
