"""Traffic models are defined separately from physical HBM measurements."""
from scripts.dg_longbench_component_accounting import work_model


def test_full_canvas_copy_and_discovery_models():
    n=256;one=256*16*512*2
    counts=dict(discovery_qk_pairs=123456,derived_projection_updated_tokens=1024,derived_cache_updated_keys=512)
    result=work_model('v2_cti_r4',[('prefill',1000,0,1000),('denoise',1256,1000,n)],counts)
    assert result['consumer_copy_traffic_model_bytes']==5*8*one
    assert result['discovery_projected_PV_valid_pairs']==123456
    assert result['derived_projection_multiply_adds']==1024*512*32
    assert work_model('dense_full_native_fix51994',[('denoise',1256,1000,n)],counts)=={}


def test_fullD512_discovery_has_two_PV_for_three_QK_passes():
    result=work_model('cumulative_d512_r4',[('denoise',443,187,256)],dict(discovery_qk_pairs=600,derived_cache_updated_keys=443))
    assert result['discovery_fullD512_PV_valid_pairs']==400
    assert result['discovery_fullD512_PV_dimension']==512
