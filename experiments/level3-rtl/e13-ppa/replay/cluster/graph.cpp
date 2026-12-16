#include "design.hpp"

int main(int argc,char** argv) try {
    check(argc==7,"usage: graph netlist.v cells.txt pins.txt banks.txt TOP output.graph");
    Source src(argv[1]);
    Design d;
    d.read_tables(argv[2],argv[3],argv[4]);
    d.index(src.view);
    d.expand(argv[5],{},true);
    d.finalize();
    d.write(argv[6]);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"graph: "<<e.what()<<'\n';
    return 1;
}
