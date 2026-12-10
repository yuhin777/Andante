# Force Block RAM inference for the banked TMEM and SMEM primitives.
set_property RAM_STYLE BLOCK [get_cells -hier -filter {NAME =~ *tmem/mem/*mem_reg*}]
set_property RAM_STYLE BLOCK [get_cells -hier -filter {NAME =~ *u_smem_fabric/u_smem/*mem_reg*}]
