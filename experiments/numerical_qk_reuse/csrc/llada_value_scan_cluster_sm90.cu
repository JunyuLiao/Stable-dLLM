// Bounded online admission over four SMs/head using Hopper cluster vote.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cmath>
#include <cstdint>
struct Params {
 const float *lm,*mu,*nu,*weight;const uint8_t *bad;
 float *state,*previous,*rmax,*rsum;uint8_t *support,*keep;
 int n,nk,h,hk,start,window;float threshold;int weighted;
};
struct alignas(128) Tile {float mu[256],lm[8];uint8_t bad[16];};
struct alignas(128) Shared {Tile tile[8];int ready[8],done[8],epoch;float risk;int first,bad,active;};
__device__ __forceinline__ void copy16(void* d,const void* s){unsigned a=(unsigned)__cvta_generic_to_shared(d);asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(a),"l"(s):"memory");}
__device__ __forceinline__ void publish(int* p,int v){unsigned a=(unsigned)__cvta_generic_to_shared(p);asm volatile("st.release.cta.shared.u32 [%0], %1;"::"r"(a),"r"(v):"memory");}
__device__ __forceinline__ int acquire(int* p){unsigned a=(unsigned)__cvta_generic_to_shared(p);int v;asm volatile("ld.acquire.cta.shared.u32 %0, [%1];":"=r"(v):"r"(a):"memory");return v;}
__device__ __forceinline__ void publish_cluster(int* p,int v){unsigned a=(unsigned)__cvta_generic_to_shared(p);asm volatile("st.release.cluster.shared::cluster.u32 [%0], %1;"::"r"(a),"r"(v):"memory");}
__device__ __forceinline__ int acquire_cluster(int* p,int rank){unsigned a=(unsigned)__cvta_generic_to_shared(p),b;int v;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(rank));asm volatile("ld.acquire.cluster.shared::cluster.u32 %0, [%1];":"=r"(v):"r"(b):"memory");return v;}
__global__ void __cluster_dims__(4,1,1) __launch_bounds__(64) scan(Params p){
 extern __shared__ __align__(128) unsigned char raw[];auto& s=*reinterpret_cast<Shared*>(raw);
 int tid=threadIdx.x,lane=tid%32,h=blockIdx.x/4,rank=blockIdx.x%4,jt=(p.nk+63)/64;
 int steps=min(p.window,jt-p.start);
 if(tid<8)s.ready[tid]=s.done[tid]=0;
 if(tid==0)s.epoch=0;
 __syncthreads();cooperative_groups::this_cluster().sync();
 if(tid>=32){
  for(int t=0;t<steps;++t){int slot=t&7;if(lane==0&&t>=8)while(acquire(&s.done[slot])<t-7){}__syncwarp();auto& v=s.tile[slot];
   for(int x=lane*4;x<256;x+=128)copy16(v.mu+x,p.mu+(h*p.window+t)*1024+(x/8)*32+rank*8+x%8);
   if(lane<2)copy16(v.lm+lane*4,p.lm+(h*p.window+t)*32+rank*8+lane*4);
   // Bad flags are byte reads, with one distinct writer for each row.
   if(lane<8)v.bad[lane]=p.bad[(h*p.window+t)*32+rank*8+lane];
   asm volatile("cp.async.commit_group; cp.async.wait_group 0;":::"memory");__syncwarp();if(lane==0)publish(&s.ready[slot],t+1);
  }
 }else{
  int row=rank*8+lane%8,channel=lane/8;float state[8];
  #pragma unroll
  for(int r=0;r<8;++r)state[r]=p.start?p.state[(h*32+row)*32+channel*8+r]:0.f;
  float maximum=p.start?p.rmax[h*32+row]:-INFINITY,denominator=p.start?p.rsum[h*32+row]:0.f;
  bool support=p.start?p.support[h*32+row]:false;float weight=(p.weighted&&row<p.n)?p.weight[row]:1.f;
  float ref=fmaxf(p.nu[h/(p.h/p.hk)],1e-12f),limit=(p.threshold*ref)*(p.threshold*ref);
  for(int t=0;t<steps;++t){int slot=t&7;if(lane==0)while(acquire(&s.ready[slot])<t+1){}__syncwarp();auto& v=s.tile[slot];float lm=v.lm[lane%8];bool active=lm>-INFINITY;
   float next=fmaxf(maximum,lm),safe=isfinite(next)?next:0.f;
   float old=exp2f((maximum-safe)*1.4426950408889634f),mass=exp2f((lm-safe)*1.4426950408889634f);
   denominator=denominator*old+mass;float eta=active?mass/fmaxf(denominator,1e-30f):0.f;float mu[8],square=0.f;
   #pragma unroll
   for(int r=0;r<8;++r){mu[r]=v.mu[(channel*8+r)*8+lane%8];float d=mu[r]-state[r];square+=d*d;}
   square+=__shfl_xor_sync(0xffffffff,square,8);square+=__shfl_xor_sync(0xffffffff,square,16);
   square*=eta*weight;square*=eta*weight;float risk=active?square:0.f;
   #pragma unroll
   for(int off=4;off;off>>=1)risk=fmaxf(risk,__shfl_xor_sync(0xffffffff,risk,off));
   bool first=__any_sync(0xffffffff,active&&!support),bad=__any_sync(0xffffffff,v.bad[lane%8]!=0),any=__any_sync(0xffffffff,active);
   if(lane==0){s.risk=risk;s.first=first;s.bad=bad;s.active=any;publish_cluster(&s.epoch,2*t+1);
    for(int peer=0;peer<4;++peer){while(acquire_cluster(&s.epoch,peer)<2*t+1){}auto* v=cooperative_groups::this_cluster().map_shared_rank(&s,peer);risk=fmaxf(risk,v->risk);first|=v->first;bad|=v->bad;any|=v->active;}
   }
   risk=__shfl_sync(0xffffffff,risk,0);first=__shfl_sync(0xffffffff,int(first),0);bad=__shfl_sync(0xffffffff,int(bad),0);any=__shfl_sync(0xffffffff,int(any),0);
   bool take=any&&(p.start+t==0||first||bad||risk>=limit);int step=p.start+t,j=step==0?jt-1:step-1;
   if(lane==0&&rank==0)p.keep[h*jt+j]=take;
   if(take){
    #pragma unroll
    for(int r=0;r<8;++r)state[r]=(1.f-eta)*state[r]+eta*mu[r];
   }
   maximum=next;support|=active&&take;
   // Prevent a fast peer overwriting its vote while another is still reading.
   if(lane==0){publish_cluster(&s.epoch,2*t+2);for(int peer=0;peer<4;++peer)while(acquire_cluster(&s.epoch,peer)<2*t+2){}}
   __syncwarp();if(lane==0)publish(&s.done[slot],t+1);
  }
  #pragma unroll
  for(int r=0;r<8;++r)p.state[(h*32+row)*32+channel*8+r]=state[r];
  if(channel==0){p.rmax[h*32+row]=maximum;p.rsum[h*32+row]=denominator;p.previous[h*32+row]=maximum+logf(fmaxf(denominator,1e-30f));p.support[h*32+row]=support;}
 }
}
extern "C" int llada_scan_launch(Params const* p,void* stream){scan<<<p->h*4,64,sizeof(Shared),(cudaStream_t)stream>>>(*p);return (int)cudaGetLastError();}
