// Bounded shared-memory tiles; amortize synchronization over 32 decisions.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
struct Params {
 const float *lm,*mu,*nu,*weight;const uint8_t *bad;
 float *state,*previous,*rmax,*rsum;uint8_t *support,*keep;
 int n,nk,h,hk,start,window;float threshold;int weighted;
};
struct alignas(128) Tile {float mu[1024],lm[32];uint8_t bad[128];};
__global__ __launch_bounds__(128) void scan(Params p){
 extern __shared__ __align__(128) unsigned char raw[];auto* tile=reinterpret_cast<Tile*>(raw);
 int t=threadIdx.x,lane=t%32,h=blockIdx.x,jt=(p.nk+63)/64,steps=min(p.window,jt-p.start);
 float state[32],maximum,denominator,weight,limit;bool support;
 if(t<32){
  #pragma unroll
  for(int r=0;r<32;++r)state[r]=p.start?p.state[(h*32+lane)*32+r]:0.f;
  maximum=p.start?p.rmax[h*32+lane]:-INFINITY;denominator=p.start?p.rsum[h*32+lane]:0.f;
  support=p.start?p.support[h*32+lane]:false;weight=(p.weighted&&lane<p.n)?p.weight[lane]:1.f;
  float ref=fmaxf(p.nu[h/(p.h/p.hk)],1e-12f);limit=(p.threshold*ref)*(p.threshold*ref);
 }
 for(int block=0;block<steps;block+=32){int count=min(32,steps-block);
  for(int x=t;x<count*1024;x+=128)tile[x/1024].mu[x%1024]=p.mu[(h*p.window+block)*1024+x];
  for(int x=t;x<count*32;x+=128){tile[x/32].lm[x%32]=p.lm[(h*p.window+block)*32+x];tile[x/32].bad[x%32]=p.bad[(h*p.window+block)*32+x];}
  __syncthreads();
  if(t<32){
   for(int it=0;it<count;++it){auto& v=tile[it];int step=p.start+block+it;float lm=v.lm[lane];bool active=lm>-INFINITY;
    float next=fmaxf(maximum,lm),safe=isfinite(next)?next:0.f;
    float old=exp2f((maximum-safe)*1.4426950408889634f),mass=exp2f((lm-safe)*1.4426950408889634f);
    denominator=denominator*old+mass;float eta=active?mass/fmaxf(denominator,1e-30f):0.f;
    float mu[32],square=0.f;
    #pragma unroll
    for(int r=0;r<32;++r){mu[r]=v.mu[r*32+lane];float d=mu[r]-state[r];square+=d*d;}
    square*=eta*weight;square*=eta*weight;float risk=active?square:0.f;
    #pragma unroll
    for(int off=16;off;off>>=1)risk=fmaxf(risk,__shfl_xor_sync(0xffffffff,risk,off));
    bool first=__any_sync(0xffffffff,active&&!support),bad=__any_sync(0xffffffff,v.bad[lane]!=0);
    bool take=__any_sync(0xffffffff,active)&&(step==0||first||bad||risk>=limit);
    if(lane==0)p.keep[h*jt+(step==0?jt-1:step-1)]=take;
    if(take){
     #pragma unroll
     for(int r=0;r<32;++r)state[r]=(1.f-eta)*state[r]+eta*mu[r];
    }
    maximum=next;support|=active&&take;
   }
  }
  __syncthreads();
 }
 if(t<32){
  #pragma unroll
  for(int r=0;r<32;++r)p.state[(h*32+lane)*32+r]=state[r];
  p.rmax[h*32+lane]=maximum;p.rsum[h*32+lane]=denominator;
  p.previous[h*32+lane]=maximum+logf(fmaxf(denominator,1e-30f));p.support[h*32+lane]=support;
 }
}
extern "C" int llada_scan_launch(Params const* p,void* stream){
 constexpr int shared=32*sizeof(Tile);static bool configured=false;
 if(!configured){auto r=cudaFuncSetAttribute(scan,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(r)return int(r);configured=true;}
 scan<<<p->h,128,shared,(cudaStream_t)stream>>>(*p);return (int)cudaGetLastError();
}
