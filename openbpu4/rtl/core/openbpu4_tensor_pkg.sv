// Private per-bank payloads. Tags travel unchanged with data through the fabric.
package openbpu4_tensor_pkg;
  typedef struct packed {
    logic [1:0] rec_id, rg;
    logic [6:0] cb;
    logic last_slice;
    logic [1:0] j, u;
    logic last_beat;
  } dot_tag_t;

  typedef struct packed {
    logic [1:0] rec_id, rg;
    logic [6:0] cb;
    logic last_slice;
    logic [7:0][3:0][31:0] data;
  } d_slice_req_t;

  typedef struct packed { logic [7:0] addr; logic [5:0] tag; } tc_c_rd_req_t;
  typedef struct packed { logic [127:0] data; logic [5:0] tag; } tc_c_rd_rsp_t;
  typedef struct packed { logic [7:0] addr; logic [6:0] tag; } tc_a_rd_req_t;
  typedef struct packed { logic [127:0] data; logic [6:0] tag; } tc_a_rd_rsp_t;
  typedef struct packed { logic [7:0] addr; logic [8:0] tag; } tc_scale_rd_req_t;
  typedef struct packed { logic [127:0] data; logic [8:0] tag; } tc_scale_rd_rsp_t;
  typedef tc_c_rd_req_t win_rd_req_t;
  typedef tc_c_rd_rsp_t win_rd_rsp_t;
  typedef struct packed {
    logic [7:0] addr;
    logic [3:0] cell_en;
    logic [127:0] data;
    logic [7:0] tag;
  } tc_d_wr_req_t;
  typedef struct packed {
    logic [7:0] addr;
    logic [3:0] cell_en;
    logic [127:0] data;
    logic [5:0] tag;
  } win_wr_req_t;
  typedef logic [7:0] tc_d_wr_ack_t;
  typedef logic [5:0] win_wr_ack_t;
endpackage
