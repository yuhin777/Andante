# Source with one named input profile before building the host or its simulator.
case $1 in
    csa24) export HISTORY=24576 HEAD_BATCHES=2 DOTS3=0 ;;
    csa24x32) export HISTORY=24576 HEAD_BATCHES=4 DOTS3=0 ;;
    csa88) export HISTORY=90112 HEAD_BATCHES=8 DOTS3=0 ;;
    dots3) export HISTORY=14336 HEAD_BATCHES=1 DOTS3=1 ;;
    *) echo "Unknown OpenBPU4 profile: $1" >&2; exit 2 ;;
esac
if ((DOTS3)) && [[ ${CSA_SCHEDULE:-reference} != reference ]]; then
    echo "CSA schedules do not apply to dots3" >&2
    exit 2
fi
