#pragma once

#include <cstdint>
#include <list>
#include <string>
#include <vector>

class kernel_info_t;
class shader_core_config;
class shader_core_ctx;
class shd_warp_t;
class simt_core_cluster;
class memory_config;
class mem_fetch;
class ptx_instruction;

namespace andante {
void configure(const std::string &verified);
bool bind(const std::string &entry, const std::list<ptx_instruction *> &code);
void allocation(uint64_t base, uint64_t size);
void launch(kernel_info_t *, const shader_core_config &, bool exclusive);
void resident(unsigned ordinal, shader_core_ctx *, simt_core_cluster *,
              const memory_config *, const std::vector<shd_warp_t *> &);
void issue(unsigned sid, unsigned warp, const ptx_instruction *, uint32_t mask);
bool waiting(unsigned sid, unsigned warp);
bool reserved(unsigned sid);
void cycle(uint64_t now);
bool response(mem_fetch *, bool &accepted);
bool made_progress();
void finish(kernel_info_t *);
}  // namespace andante
