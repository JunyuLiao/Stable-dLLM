"""Independent enumeration of native causal/window opportunity denominators."""
import pytest
from experiments.diffusiongemma_longbench_20261117.work_accounting import valid_pairs


@pytest.mark.parametrize('phase',['denoise','prefill','commit'])
@pytest.mark.parametrize('length,start,n',[(1,0,1),(69,65,4),(256,0,128),(443,187,256),(32768,32513,255),(131072,130816,256)])
def test_pairs_against_row_and_window_enumeration(phase,length,start,n):
    global_count=local_count=0
    for q in range(start,start+n):
        end=length if phase=='denoise' else q+1
        global_count+=end
        lo=max(0,q-1023);hi=min(end,q+1024)
        local_count+=max(0,hi-lo)
    assert valid_pairs(phase,length,start,n)==dict(global_pairs=global_count*80,local_pairs=local_count*400)
