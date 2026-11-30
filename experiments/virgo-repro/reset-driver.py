"""Enable Vortex runtime assertions when the harness releases reset."""
from pathlib import Path
import sys

main = Path(sys.argv[1])
text = main.read_text()
anchor = "        topp->eval();"
if text.count(anchor) != 1:
    raise ValueError("Unexpected Verilator --main driver")
if "contextp->assertOn(" not in text:
    text = text.replace('#include "VTestDriver.h"',
                        '#include "VTestDriver.h"\n#include "VTestDriver___024root.h"')
    main.write_text(text.replace(anchor, "        contextp->assertOn(contextp->time() != 0 && "
                                 "!topp->rootp->TestDriver__DOT__reset);\n" + anchor))
