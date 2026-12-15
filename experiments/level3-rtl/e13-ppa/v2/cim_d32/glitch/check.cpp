// Local unit tests for scalar reconvergence and pulse suppression.
#include "wave_core.inc"

Signal xor_pair(int a,int b,int scale,int skew=0) {
    vector<Signal> n(2);
    launch(n[0],1,a,false);
    launch(n[1],1,b,false);
    Signal x;
    x.arity=2;
    x.table=6;
    for(int j=0;j<2;j++) {
        x.in[j].id=j;
        x.in[j].wire[1]=j*skew;
        fill(x.in[j].path,x.in[j].path+4,2000);
    }
    combinational(x,n,false,scale);
    x.measure(true);
    assert(x.value==0 && x.stable==0);
    return x;
}

int main() {
    auto equal=xor_pair(5000,5000,100);
    assert(equal.toggles==0 && !equal.rejected);
    auto short_pair=xor_pair(5000,6200,100);
    assert(short_pair.toggles==0 && short_pair.rejected==1);
    auto full=xor_pair(5000,7200,100);
    assert(full.toggles==2 && full.duration1==2200 && full.pulses[2]==1);
    assert(xor_pair(5000,7200,150).toggles==0);
    assert(xor_pair(5000,6200,50).toggles==2);
    assert(xor_pair(5000,6200,100,1100).duration1==2300);
    assert(xor_pair(5000,7000,100).duration1==2000);
    // The downstream inverter sees a pulse returning well before its delay.
    Signal inv;
    inv.arity=1;
    inv.table=1;
    inv.value=1;
    inv.in[0].id=0;
    fill(inv.in[0].path,inv.in[0].path+2,3500);
    combinational(inv,vector<Signal>{full},false,100);
    inv.measure(true);
    assert(inv.duration1==period && inv.toggles==0 && inv.rejected==1);
    Signal constant;
    constant.value=0;
    launch(constant,1,6200,false);
    constant.measure(true);
    assert(constant.duration1==period-6200 && constant.toggles==1);
    cout<<"reconvergence, filtering, clock-window and wire ordering checks passed\n";
}
