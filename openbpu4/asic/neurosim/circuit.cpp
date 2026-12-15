// E13 component adapter for NeuroSim DCIM V1.0. See source.json and ../README.md.
// Units at this boundary are SI. Each invocation describes one activated mat.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include "Buffer.h"
#include "Param.h"
#include "constant.h"
#include "formula.h"

Param *param;
using Measurements = std::map<std::string, double>;

static void gate(Measurements &m, const std::string &name, int kind, int inputs,
                 double wn, double wp, const Technology &tech) {
    double h, w, ci, co;
    CalculateGateArea(kind, inputs, wn, wp, MAX_TRANSISTOR_HEIGHT * tech.featureSize, tech, &h, &w);
    CalculateGateCapacitance(kind, inputs, wn, wp, h, tech, &ci, &co);
    m[name + "_m2"] = h * w;
    m[name + "_w"] = CalculateGateLeakage(kind, inputs, wn, wp, param->temp, tech) * tech.vdd;
    m[name + "_in_f"] = ci;
    m[name + "_out_f"] = co;
    m[name + "_ohm"] = std::max(inputs * CalculateOnResistance(wn, NMOS, param->temp, tech),
                               CalculateOnResistance(wp, PMOS, param->temp, tech));
}

// Undo the mixed nm/m adjustment in the pinned constructor, then use nm throughout.
static double consistent(double literal, double aspect, double width_nm) {
    const double fraction = (2 * aspect + 1) * param->barrierthickness / (aspect * width_nm);
    return literal * (1 - fraction) / (1 - 1e9 * fraction);
}

static Measurements evaluate(int rows, int cols, bool dual, double pitch, bool repair) {
    // Static storage zero-initializes unused upstream fields before construction.
    static Param defaults;
    static InputParameter input{};
    static Technology tech;
    static MemCell cell{};
    param = &defaults;
    if (rows < 16 || rows > 256 || cols < 8 || cols > 256 || pitch < 1 ||
        param->technode != 7 || param->temp != 300 || param->memcelltype != 1 ||
        param->synchronous || param->validated || param->numColMuxed != 1)
        throw std::runtime_error("Unsupported mat or process");

    input.deviceRoadmap = LSTP;
    input.transistorType = conventional;
    input.processNode = param->technode;
    input.temperature = param->temp;
    tech.Initialize(input.processNode, input.deviceRoadmap, input.transistorType);
    const double v = tech.vdd, f = tech.featureSize;
    const int temp = input.temperature;
    const double n = MIN_NMOS_SIZE * f;
    cell.memCellType = Type::SRAM;
    cell.accessType = CMOS_access;
    cell.featureSize = f;
    cell.widthSRAMCellNMOS = param->widthSRAMCellNMOS;
    cell.widthSRAMCellPMOS = param->widthSRAMCellPMOS;
    cell.widthAccessCMOS = param->widthAccessCMOS;
    cell.minSenseVoltage = param->minSenseVoltage;
    cell.heightInFeatureSize = param->heightInFeatureSizeSRAM;
    param->widthInFeatureSizeSRAM *= pitch;
    cell.widthInFeatureSize = param->widthInFeatureSizeSRAM;

    Measurements m;
    m["node_m"] = f;
    m["temperature_k"] = temp;
    m["vdd_v"] = v;
    m["sense_v"] = cell.minSenseVoltage;
    m["literal_m0_ohm_m"] = param->Metal0_unitwireresis;
    m["literal_m1_ohm_m"] = param->Metal1_unitwireresis;
    if (repair) {
        param->Metal0_unitwireresis = consistent(param->Metal0_unitwireresis, param->AR_Metal0, param->Metal0);
        param->Metal1_unitwireresis = consistent(param->Metal1_unitwireresis, param->AR_Metal1, param->Metal1);
    }
    m["m0_ohm_m"] = param->Metal0_unitwireresis;
    m["m1_ohm_m"] = param->Metal1_unitwireresis;
    gate(m, "inv", INV, 1, n, n * tech.pnSizeRatio, tech);
    gate(m, "nand", NAND, 2, 2 * n, n * tech.pnSizeRatio, tech);

    Buffer b(input, tech, cell);
    b.Initialize(rows * cols, cols, 1, param->Metal1_unitwireresis, param->clkFreq, true);
    b.CalculateArea(0, b.lengthRow, NONE);
    b.senseAmp.CalculateArea(0, b.lengthRow, NONE);
    if (b.wlDecoder.numColInv <= 0 || b.wlDecoder.numNor < rows)
        throw std::runtime_error("Decoder does not cover the array");
    b.wlDecoder.CalculateLatency(1e20, b.capRow1, 0, b.resRow, cols, 1, 1);
    b.precharger.CalculateLatency(1e20, b.capCol, 1, 1);
    b.sramWriteDriver.CalculateLatency(1e20, b.capCol, b.resCol, 1);
    b.senseAmp.CalculateLatency(1);
    b.wlDecoder.CalculatePower(1, 1);
    b.precharger.CalculatePower(1, 1);
    b.sramWriteDriver.CalculatePower(1);
    b.senseAmp.CalculatePower(1);
    b.dff.Initialize(1, param->clkFreq);
    b.dff.CalculateArea(0, 0, NONE);
    b.dff.CalculatePower(1, 1, false);
    m["dff_m2"] = b.dff.area;
    m["dff_j"] = b.dff.readDynamicEnergy;
    m["dff_w"] = b.dff.leakage;
    b.dff.CalculatePower(1, 0, false);
    m["dff_clock_j"] = b.dff.readDynamicEnergy;

    // Dual port proxy has separate differential bitlines and wordlines for
    // one write and one read. Only the write port has drivers, only read senses.
    const int ports = dual ? 2 : 1;
    const double pull = CalculateOnResistance(2 * f * cell.widthSRAMCellNMOS, NMOS, temp, tech);
    const double inv = CalculateGateLeakage(INV, 1, 2 * f, 2 * f, temp, tech);
    const double pass = CalculateGateLeakage(INV, 1, 2 * f, 0, temp, tech);
    const double cellCap = b.capSRAMCell + (ports - 1) * b.capCellAccess;
    const double discharge = (b.resCellAccess + pull + b.resCol * (rows + 1.0) / (2 * rows))
                             * b.capCol * std::log(v / (v - cell.minSenseVoltage / 2));
    m["cell_m2"] = b.memoryArea;
    m["cell_w"] = (2 * inv + 2 * ports * pass) * rows * cols * v;
    m["cell_flip_j"] = cellCap * v * v;
    m["cell_cap_f"] = cellCap;
    m["cell_rc_s"] = (pull + b.resCellAccess) * cellCap;
    m["decoder_m2"] = b.wlDecoder.area * ports;
    m["decoder_w"] = b.wlDecoder.leakage * ports;
    m["decoder_rows"] = b.wlDecoder.numNor;
    m["decoder_read_j"] = b.wlDecoder.readDynamicEnergy;
    m["decoder_write_j"] = b.wlDecoder.writeDynamicEnergy;
    m["decoder_read_s"] = b.wlDecoder.readLatency;
    m["decoder_write_s"] = b.wlDecoder.writeLatency;
    m["row_m"] = b.lengthRow;
    m["row_ohm"] = b.resRow;
    m["row_f"] = b.capRow1;
    m["row_j"] = b.capRow1 * v * v;
    m["col_m"] = b.lengthCol;
    m["col_ohm"] = b.resCol;
    m["col_f"] = b.capCol;
    m["col_discharge_s"] = discharge;
    m["precharge_m2"] = b.precharger.area * ports;
    m["precharge_w"] = b.precharger.leakage * ports;
    m["precharge_read_j"] = b.precharger.readDynamicEnergy;
    m["precharge_write_j"] = b.precharger.writeDynamicEnergy;
    m["precharge_read_s"] = b.precharger.readLatency;
    m["precharge_write_s"] = b.precharger.writeLatency;
    m["sense_m2"] = b.senseAmp.area;
    m["sense_w"] = b.senseAmp.leakage;
    m["sense_j"] = b.senseAmp.readDynamicEnergy;
    m["sense_s"] = b.senseAmp.readLatency;
    m["driver_m2"] = b.sramWriteDriver.area;
    m["driver_w"] = b.sramWriteDriver.leakage;
    m["driver_j"] = b.sramWriteDriver.writeDynamicEnergy;
    m["driver_s"] = b.sramWriteDriver.writeLatency;
    // Supplementary energy probe only. Do not change any active mat total.
    // Voltage sensing uses pass isolation. Precharger power in the upstream
    // circuit excludes switching of its own enable and equalizer gate loads.
    const double pre = 2 * CalculateGateCap(b.precharger.widthPMOSBitlinePrecharger, tech)
                       + CalculateGateCap(b.precharger.widthPMOSBitlineEqual, tech);
    const double sae = CalculateGateCap(2 * W_SENSE_EN * f, tech)
                       + CalculateGateCap(2 * W_SENSE_ISO * f, tech);
    m["probe_precharge_control_j"] = pre * cols * v * v;
    m["probe_sense_control_j"] = sae * cols * v * v;
    m["probe_precharge_drain_f"] = b.precharger.capOutputBitlinePrecharger;
    m["probe_driver_drain_f"] = b.sramWriteDriver.capInvOutput;
    m["probe_isolation_drain_f"] = CalculateDrainCap(2 * W_SENSE_ISO * f, PMOS,
                                                     b.senseAmp.pitchSenseAmp, tech);
    return m;
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const auto m = evaluate(std::stoi(argv[1]), std::stoi(argv[2]), std::stoi(argv[3]),
                            std::stod(argv[4]), std::stoi(argv[5]));
    std::cout << std::setprecision(17);
    for (const auto &pair : m) {
        if (!std::isfinite(pair.second) || pair.second <= 0)
            throw std::runtime_error("Invalid " + pair.first);
        std::cout << pair.first << ' ' << pair.second << '\n';
    }
}
