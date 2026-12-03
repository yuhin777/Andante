# Run from the configured Vortex sim/rtlsim directory with both makefiles.
window-fairness:
	$(VERILATOR_PATH)/bin/verilator --binary --timing --assert -Wno-fatal -DNDEBUG \
	    -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32 $(CONFIGS) $(RTL_INCLUDE) \
	    $(RTL_PKGS) $(ANDANTE_ROOT)/integration/vortex/checks/window_fairness_tb.sv \
	    --top-module window_fairness_tb --Mdir $(ROOT_DIR)/window_fairness.obj_dir
	$(ROOT_DIR)/window_fairness.obj_dir/Vwindow_fairness_tb
