// Online V2-CTI admission, one query row/lane, async bounded-summary producer.
// Junyu Gaussian32 routing; this study's CTI/C-gate order and schedule variant.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

struct Params {
 const float *lm,*mu,*nu,*weight;const uint8_t *bad;
 float *state,*previous,*rmax,*rsum;uint8_t *support,*keep;
 int n,nk,h,hk,start,window;float threshold;int weighted;
};
struct alignas(128) Tile {float mu[1024],lm[32];uint8_t bad[128];};
struct alignas(128) Shared {Tile tile[8];int ready[8],done[8];};
__device__ __forceinline__ void copy16(void* d,const void* s){
 unsigned a=(unsigned)__cvta_generic_to_shared(d);
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(a),"l"(s):"memory");
}
__device__ __forceinline__ void publish(int* p,int v){
 unsigned a=(unsigned)__cvta_generic_to_shared(p);
 asm volatile("st.release.cta.shared.u32 [%0], %1;"::"r"(a),"r"(v):"memory");
}
__device__ __forceinline__ int acquire(int* p){
 unsigned a=(unsigned)__cvta_generic_to_shared(p);int v;
 asm volatile("ld.acquire.cta.shared.u32 %0, [%1];":"=r"(v):"r"(a):"memory");return v;
}
__global__ __launch_bounds__(64) void scan(Params p){
 extern __shared__ __align__(128) unsigned char raw[];auto& s=*reinterpret_cast<Shared*>(raw);
 int tid=threadIdx.x,lane=tid%32,h=blockIdx.x,jt=(p.nk+63)/64;
 int steps=min(p.window,jt-p.start);
 if(tid<8)s.ready[tid]=s.done[tid]=0;
 __syncthreads();
 if(tid>=32){
  for(int t=0;t<steps;++t){int slot=t&7;
   if(lane==0&&t>=8)while(acquire(&s.done[slot])<t-7){}
   __syncwarp();auto& v=s.tile[slot];
   for(int x=lane*4;x<1024;x+=128)copy16(v.mu+x,p.mu+(h*p.window+t)*1024+x);
   if(lane<8)copy16(v.lm+lane*4,p.lm+(h*p.window+t)*32+lane*4);
   if(lane<2)copy16(v.bad+lane*16,p.bad+(h*p.window+t)*32+lane*16);
   asm volatile("cp.async.commit_group; cp.async.wait_group 0;":::"memory");
   __syncwarp();if(lane==0)publish(&s.ready[slot],t+1);
  }
 }else{
  float state[32];
  #pragma unroll
  for(int r=0;r<32;++r)state[r]=p.start?p.state[(h*32+lane)*32+r]:0.f;
  float maximum=p.start?p.rmax[h*32+lane]:-INFINITY;
  float denominator=p.start?p.rsum[h*32+lane]:0.f;
  bool support=p.start?p.support[h*32+lane]:false;
  float weight=(p.weighted&&lane<p.n)?p.weight[lane]:1.f;
  float ref=fmaxf(p.nu[h/(p.h/p.hk)],1e-12f),limit=(p.threshold*ref)*(p.threshold*ref);
  for(int t=0;t<steps;++t){int slot=t&7;
   if(lane==0)while(acquire(&s.ready[slot])<t+1){}
   __syncwarp();auto& v=s.tile[slot];float lm=v.lm[lane];bool active=lm>-INFINITY;
   float next=fmaxf(maximum,lm),safe=isfinite(next)?next:0.f;
   float old=exp2f((maximum-safe)*1.4426950408889634f),mass=exp2f((lm-safe)*1.4426950408889634f);
   denominator=denominator*old+mass;float eta=active?mass/fmaxf(denominator,1e-30f):0.f;
   float mu[32],square=0.f;
   #pragma unroll
   for(int r=0;r<32;++r){mu[r]=v.mu[r*32+lane];float d=mu[r]-state[r];square+=d*d;}
   square*=eta*weight;square*=eta*weight;
   float risk=active?square:0.f;
   #pragma unroll
   for(int off=16;off;off>>=1)risk=fmaxf(risk,__shfl_xor_sync(0xffffffff,risk,off));
   bool first=__any_sync(0xffffffff,active&&!support),bad=__any_sync(0xffffffff,v.bad[lane]!=0);
   bool take=__any_sync(0xffffffff,active)&&(p.start+t==0||first||bad||risk>=limit);
   int step=p.start+t,j=step==0?jt-1:step-1;
   if(lane==0)p.keep[h*jt+j]=take;
   if(take){
    #pragma unroll
    for(int r=0;r<32;++r)state[r]=(1.f-eta)*state[r]+eta*mu[r];
   }
   maximum=next;support|=active&&take;
   __syncwarp();if(lane==0)publish(&s.done[slot],t+1);
  }
  #pragma unroll
  for(int r=0;r<32;++r)p.state[(h*32+lane)*32+r]=state[r];
  p.rmax[h*32+lane]=maximum;p.rsum[h*32+lane]=denominator;
  p.previous[h*32+lane]=maximum+logf(fmaxf(denominator,1e-30f));p.support[h*32+lane]=support;
 }
}
extern "C" int llada_scan_launch(Params const* p,void* stream){
 scan<<<p->h,64,sizeof(Shared),(cudaStream_t)stream>>>(*p);return (int)cudaGetLastError();
}
