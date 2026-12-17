"""Specialize the unmodified E12 AXI pin model for exact 300 MHz."""
from pathlib import Path
import sys


def replace(text, before, after, count=1):
    if text.count(before) != count:
        raise ValueError(f"Review the 300 MHz service specialization at {before!r}")
    return text.replace(before, after)


def prepare(out):
    # Use thirds of a picosecond for *all* calculations, including response ages.
    root = Path("openbpu4")
    src = (root / "sim/absolute_service.h").read_text()
    start = src.index("    static Time period(")
    end = src.index("    static void require", start)
    src = src[:start] + '''    static Time period(const char* mode) {
        if (mode && !std::strcmp(mode, "300MHz")) return 10000;
        throw std::invalid_argument("Expected 300MHz");
    }
''' + src[end:]
    src = replace(src, "SlotPs = 5000", "SlotPs = 15000")
    (out / "stream_service.h").write_text(src)
    test = (root / "test/kernel/check_absolute_service.cpp").read_text()
    test = test[:test.index("void fractional()")] + "}\n"
    test = replace(test, "bus.core_ps < 5000", "bus.core_ps < AxiService::SlotPs")
    test = replace(test, "../../sim/absolute_service.h", "stream_service.h")
    test = replace(test, "(period ? std::stoull(period) : 5000)", "10000")
    test = replace(test, "slot * 5000", "slot * 15000", count=2)
    test = replace(test, "delay * 5000", "delay * 15000")
    (out / "check.cpp").write_text(test + '''int main() {
    calendar("300MHz");
    differential("300MHz");
    std::cout << "PASS 300 MHz calendar and pin ordering, 5000 ps slots" << std::endl;
}
''')


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
