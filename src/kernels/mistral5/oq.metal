// FITQ SyAv coefficients and bit windows, FORMAT section 6 (Morrowmake/fitq, CC BY 4.0).
// The up and down projections below operate in the rotated basis.
constant uint m5_mul[4] = {0x229c08b7u, 0x1721c301u, 0x1cbe79b1u, 0xef93fdedu};

// A half at exponent 10 has unit spacing. Insert four unsigned
// bytes into the mantissas in two integer operations per pair.
inline half4 m5_byte_bias(uint v) {
  return as_type<half4>(uint2(v&0x00ff00ffu,(v>>8)&0x00ff00ffu)|0x64006400u).xzyw;
}
template<uint W, uint NR, uint NS=1>
inline void m5_dot(device const uint4* weights, device const float* input, device float* out,
                   constant uint2& shape, uint lane, uint2 gid, uint expert, uint4 slots=uint4(0)) {
  constexpr uint extra = W / 4 - 4;
  constexpr uint stride = W / 2;
  const uint n = shape.x, k = shape.y;
  const uint r = gid.x * NR;
  const uint group = (r >> 2) & 3;
  const uint row0 = (expert * n + r) >> 4;
  float acc[NS][NR] = {};
  for (uint col = 0; col < k; col += 512) {
    uint count = min(32u, (k-col) / 16);
    if (lane >= count) continue;
    device const uint4* t = weights + (row0 * (k / 16) + col / 16) * (W / 4) + lane;
    uint4 front = t[group * count];
    uint words[1 + W/4];
    uint last = ((group+3) & 3) * extra + extra - 1;
    words[0] = t[(4 + last / 4) * count][last % 4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) words[i+1] = front[i];
    #pragma unroll
    for (uint i = 0; i < extra; ++i) {
      uint pos = group * extra + i;
      words[5+i] = t[(4 + pos / 4) * count][pos % 4];
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
      float4 x[NS];
      #pragma unroll
      for (uint z=0;z<NS;z++) {
        uint slot=NS==1 ? gid.y : slots[z];
        x[z]=slot==0xffffffffu ? float4(0) : ((device const float4*)input)[(slot*k+col)/4+lane*4+j];
      }
      #pragma unroll
      for (uint q = 0; q < NR; ++q) {
        uint shift = (4 * ((r & 3u) + q) + j + 1) * stride;
        uint a = shift / 32, b = shift % 32;
        uint v = b ? (words[a] << b) | (words[a+1] >> (32-b)) : words[a];
        uint h = v * m5_mul[j];
        uint bytes = h + (h & 0x87878787u) * 17u;
        float4 w = float4(m5_byte_bias(bytes)) - 1150.35546875f;
        #pragma unroll
        for (uint z=0;z<NS;z++) acc[z][q] += dot(w,x[z]);
      }
    }
  }
  #pragma unroll
  for (uint q = 0; q < NR; ++q) {
    #pragma unroll
    for (uint z=0;z<NS;z++) {
      uint slot=NS==1 ? gid.y : slots[z];
      float sum=simd_sum(acc[z][q]);
      if (!lane && slot!=0xffffffffu) out[slot*n+r+q]=sum;
    }
  }
}

#define M5_PROJ(NAME,W,NR) \
kernel void NAME(device const uint4* weights [[buffer(0)]], device const float* x [[buffer(1)]], \
                 device float* out [[buffer(2)]], constant uint2& shape [[buffer(3)]], \
                 uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) { \
  m5_dot<W,NR>(weights,x,out,shape,lane,gid,gid.y); \
}
M5_PROJ(m5_t25_r1,20,1)
M5_PROJ(m5_t25_r2,20,2)
M5_PROJ(m5_t25_r4,20,4)
M5_PROJ(m5_t30_r1,24,1)
M5_PROJ(m5_t30_r2,24,2)
M5_PROJ(m5_t30_r4,24,4)
#undef M5_PROJ

#define M5_ROUTED(NAME,W) \
kernel void NAME(device const uint4* weights [[buffer(0)]], device const float* x [[buffer(1)]], \
                 device float* out [[buffer(2)]], device const uint* ids [[buffer(3)]], constant uint2& shape [[buffer(4)]], \
                 uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) { \
  m5_dot<W,4>(weights,x,out,shape,lane,gid,ids[gid.y]); \
}
M5_ROUTED(m5_route25,20)
M5_ROUTED(m5_route30,24)
#undef M5_ROUTED

constant uint m5_c0[4] = {0xa4b0a0d3,0x56a38bfb,0x67bc822d,0xed744423};
constant uint m5_c1[4] = {0xca260199,0xe0a3bae7,0x30541ca5,0x6764aa37};

kernel void m5_t6(device const uint4* w, device const float4* x, device float* out, constant uint2& shape,
                  uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  uint g = gid.x % 4, k = shape.y;
  float4 sum = 0;
  for (uint col = 0; col < k; col += 512) {
    uint count = min(32u, (k-col)/16);
    if (lane >= count) continue;
    device const uint4* t = w + ((gid.x/4)*(k/16) + col/16)*12 + lane;
    uint4 f0 = t[g*count], f1 = t[(4+2*g)*count], c = t[(5+2*g)*count];
    uint prev = t[(5+2*((g+3)%4))*count].w;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
      uint u = r == 0 ? prev : c[r-1];
      uint v = c[r];
      #pragma unroll
      for (uint j = 0; j < 4; ++j) {
        uint z = j == 3 ? v : (u << (8*j+8)) | (v >> (24-j*8));
        uint a = z*m5_c0[j], b = z*m5_c1[j];
        uint f = r < 2 ? f0[2*r+j/2] : f1[2*(r-2)+j/2];
        uint d = (a - 15u*((a>>4)&0x0f0f0f0fu) + (b&0x0f0f0f0fu))*4u
                 + ((f >> (4*(j%2)))&0x0f0f0f0fu)*3u;
        float4 val = float4((uint4(d) >> uint4(0,8,16,24)) & 255u) - 112.5f;
        sum[r] += dot(val,x[(gid.y*k+col)/4+lane*4+j]);
      }
    }
  }
  sum = simd_sum(sum);
  if (!lane) ((device float4*)out)[gid.y*(shape.x/4)+gid.x] = sum;
}

inline float m5_bf(float x) { return as_type<float>((as_type<uint>(x)+32767u+((as_type<uint>(x)>>16)&1u))&0xffff0000u); }
inline float m5_read(ushort x) { return as_type<float>(uint(x)<<16); }
inline float m5_relu(float x) {
  float v = max(0.f,m5_bf(16.f*tanh(x/16.f)));
  return m5_bf(v*v);
}

kernel void m5_in(device const float* x, device const uint* signs, device float* y,
                  device const uint* ids, constant uint4& s, uint tid [[thread_index_in_threadgroup]],
                  uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float a[4096];
  uint rot = s.y, base = rot*gid.x, expert = s.z == 2 ? ids[gid.y] : 0;
  for (uint i=tid;i<rot;i+=256) {
    uint j = base+i;
    float v = x[(s.z == 1 ? gid.y/10 : gid.y)*s.x+j];
    if ((signs[(expert*s.x+j)/32] >> (j%32)) & 1) v=-v;
    for (uint h=1;h<32;h*=2) {
      float u=simd_shuffle_xor(v,h);
      v=(i&h) ? u-v : u+v;
    }
    a[i]=v;
  }
  for (uint h=32;h<rot;h*=2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<rot/2;i+=256) {
      uint j = i+(i&~(h-1));
      float u = a[j], v = a[j+h];
      a[j] = u+v; a[j+h] = u-v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=tid;i<rot;i+=256) {
    if (s.w==0xffffffffu) ((device half*)y)[gid.y*s.x+base+i]=half(a[i]/64.f);
    else if (s.w) ((device half*)y)[(base+i)*s.w+gid.y]=half(a[i]/64.f);
    else y[gid.y*s.x+base+i] = float(half(a[i]/64.f))*64.f;
  }
}

kernel void m5_out(device const float* x, device const float* scales, device const uint* signs,
                   device float* y, device const uint* ids, constant uint4& s,
                   uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  uint row = gid.x*128 + lane*4;
  uint offset = gid.y*s.x+row;
  uint w = (s.z ? ids[gid.y]*s.x : 0)+row;
  float4 a = ((device const float4*)x)[offset/4] * ((device const float4*)scales)[w/4] * rsqrt(float(s.y*128));
  a = float4(a.x+a.y,a.x-a.y,a.z+a.w,a.z-a.w);
  a = float4(a.xy+a.zw,a.xy-a.zw);
  for (uint h=1;h<32;h*=2) {
    float4 v = simd_shuffle_xor(a,h);
    a = (lane&h) ? v-a : a+v;
  }
  uint mask = signs[w/32] >> (w%32);
  for (uint i=0;i<4;i++) {
    float val = m5_bf((mask & (1u<<i)) ? -a[i] : a[i]);
    y[offset+i] = s.w ? m5_relu(val) : val;
  }
}

kernel void m5_embedding(device const uint* tok, device const uchar* w, device const ushort* scales,
                         device const ushort* biases, device float* streams, constant uint& pos,
                         uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x, row = tok[pos+gid.y], at = row*3072+i;
  float x = m5_bf(m5_read(scales[at/64])*float(w[at])+m5_read(biases[at/64]));
  for (uint j=0;j<3;j++) streams[(gid.y*3+j)*3072+i] = x;
}

kernel void m5_affine(device const float4* x, device const uchar4* w, device const ushort* scales,
                      device const ushort* biases, device float* out, constant uint2& shape,
                      uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  uint k = shape.y;
  float v = 0;
  for (uint j=lane;j<k/4;j+=32) {
    uint i = gid.x*(k/4)+j;
    float4 a = float4(w[i])*m5_read(scales[i/16])+m5_read(biases[i/16]);
    v += dot(x[gid.y*(k/4)+j],a);
  }
  v = simd_sum(v);
  if (!lane) out[gid.y*shape.x+gid.x] = shape.x==262144 ? v : m5_bf(v);
}

kernel void m5_bf16(device const float* x, device const ushort* w, device float* y,
                    constant uint2& shape, uint lane [[thread_index_in_simdgroup]],
                    uint2 gid [[threadgroup_position_in_grid]]) {
  float v=0;
  for (uint j=lane;j<shape.y;j+=32) v+=x[gid.y*shape.y+j]*m5_read(w[gid.x*shape.y+j]);
  v=simd_sum(v);
  if (!lane) y[gid.y*shape.x+gid.x]=m5_bf(v);
}

kernel void m5_norm(device const float* x, device const ushort* w, device const float* mix,
                    device float* out, constant uint2& shape,
                    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  threadgroup float scratch[32];
  uint width = shape.x, start=row*width;
  float sum=0;
  float values[12];
  float weights[3];
  if(shape.y) for(uint r=0;r<3;r++) weights[r]=m5_bf(sigmoid(mix[r]));
  for (uint j=t;j<width;j+=256) {
    float a=0;
    if (shape.y) {
      for (uint r=0;r<3;r++) a+=x[3*start+r*width+j]*weights[r];
      a=m5_bf(a);
    } else a=x[start+j];
    values[j/256]=a;
    sum+=a*a;
  }
  float scale=rsqrt(tg_sum(sum,scratch,t,256)/float(width)+1e-5f);
  for (uint j=t;j<width;j+=256) out[start+j]=m5_bf(values[j/256]*scale*m5_read(w[j]));
}

kernel void m5_write(device float* streams, device const float* update, device const float* w,
                     device const float* retention, device const float* shared, constant uint& add,
                     uint i [[thread_position_in_grid]]) {
  float val=update[i];
  if (add) val=m5_bf(val+shared[i]);
  for (uint j=0;j<3;j++) {
    uint ix=(i/3072*3+j)*3072+i%3072;
    streams[ix]=m5_bf(streams[ix]*(1.f-0.1f*sigmoid(-retention[j]))+val*(2.f*sigmoid(w[j])));
  }
}

kernel void m5_route(device const float* logits, device const float* bias, device uint* ids,
                     device float* weights, uint lane [[thread_index_in_simdgroup]],
                     uint row [[threadgroup_position_in_grid]]) {
  float keys[16];
  for (uint j=0;j<16;j++) {
    uint i=lane+32*j;
    keys[j]=sigmoid(logits[row*512+i])+bias[i];
  }
  float scores[10], total=0;
  for (uint j=0;j<10;j++) {
    float best=-INFINITY;
    uint ix=0;
    for (uint b=0;b<16;b++) if (keys[b]>best) { best=keys[b]; ix=b; }
    float win=simd_max(best);
    uint id=simd_min(win==best ? ix*32+lane : 512u);
    id=min(id,511u);
    if (id%32==lane) keys[id/32]=-INFINITY;
    if (!lane) ids[row*10+j]=id;
    scores[j]=sigmoid(logits[row*512+id]);
    total+=scores[j];
  }
  if (lane<10) weights[row*10+lane]=m5_bf(3.16f*scores[lane]/max(total,1e-20f));
}

kernel void m5_combine(device const float* x, device const float* weights, device float* y,
                       uint i [[thread_position_in_grid]]) {
  uint base=i/768*10;
  float val=0;
  for (uint j=0;j<10;j++) val+=m5_bf(x[(base+j)*768+i%768]*weights[base+j]);
  y[i]=m5_bf(val);
}

kernel void m5_unpack(device const uint4* w, device uint* out, constant uint2& shape,
                  uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  uint g = gid.x % 4, k = shape.y;

  for (uint col = 0; col < k; col += 512) {
    uint count = min(32u, (k-col)/16);
    if (lane >= count) continue;
    device const uint4* t = w + ((gid.x/4)*(k/16) + col/16)*12 + lane;
    uint4 f0 = t[g*count], f1 = t[(4+2*g)*count], c = t[(5+2*g)*count];
    uint prev = t[(5+2*((g+3)%4))*count].w;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
      uint u = r == 0 ? prev : c[r-1];
      uint v = c[r];
      #pragma unroll
      for (uint j = 0; j < 4; ++j) {
        uint z = j == 3 ? v : (u << (8*j+8)) | (v >> (24-j*8));
        uint a = z*m5_c0[j], b = z*m5_c1[j];
        uint f = r < 2 ? f0[2*r+j/2] : f1[2*(r-2)+j/2];
        uint d = (a - 15u*((a>>4)&0x0f0f0f0fu) + (b&0x0f0f0f0fu))*4u
                 + ((f >> (4*(j%2)))&0x0f0f0f0fu)*3u;

        out[(gid.x*4+r)*(k/4)+col/4+lane*4+j]=d;
      }
    }
  }
}

kernel void m5_dense_vec(device const uchar4* w, device const float4* x, device float* out, constant uint2& s,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  float4 sums=0;
  uint k=s.y/4;
  for (uint j=lane;j<k;j+=32) {
    float4 v=x[gid.y*k+j];
    #pragma unroll
    for (uint i=0;i<4;i++) sums[i]+=dot(v,float4(m5_byte_bias(as_type<uint>(w[(4*gid.x+i)*k+j])))-1136.5f);
  }
  sums=simd_sum(sums);
  if (!lane) ((device float4*)out)[gid.y*(s.x/4)+gid.x]=sums;
}

kernel void m5_dense_mm(device const uchar2* w, device const float* x, device float* out, constant uint4& s,
                        uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  uint q=lane/4;
  uint r=(q&4)+(lane/2)%4, c=(q&2)*2+(lane%2)*2;
  uint n=gid.x*32, m=gid.y*32;
  simdgroup_float8x8 acc[4][4];
  for (int i=0;i<4;i++) for (int j=0;j<4;j++) acc[i][j]=simdgroup_float8x8(0);
  for (uint k=0;k<s.y;k+=8) {
    simdgroup_half8x8 a[4];
    #pragma unroll
    for (int i=0;i<4;i++) {
      half2 v=half2(w[((n+i*8+r)*s.y+k+c)/2])-half(112.5f);
      a[i].thread_elements()[0]=v.x;
      a[i].thread_elements()[1]=v.y;
    }
    #pragma unroll
    for (int j=0;j<4;j++) {
      simdgroup_half8x8 b;
      uint row=m+8*j+c;
      if (s.w) {
        // Packed transposes have no padding. Odd strides can start on a high half.
        uint base=(k+r)*s.z;
        if ((s.z&31u)==0) {
          half2 v=((device const half2*)x)[(base+row)/2];
          b.thread_elements()[0]=v.x;
          b.thread_elements()[1]=v.y;
        } else {
          device const half* xt=(device const half*)x;
          b.thread_elements()[0]=xt[base+min(row,s.z-1)];
          b.thread_elements()[1]=xt[base+min(row+1,s.z-1)];
        }
      } else {
        b.thread_elements()[0]=half(x[min(row,s.z-1)*s.y+k+r]/64.f);
        b.thread_elements()[1]=half(x[min(row+1,s.z-1)*s.y+k+r]/64.f);
      }
      for (int i=0;i<4;i++) simdgroup_multiply_accumulate(acc[i][j],a[i],b,acc[i][j]);
    }
  }
  for (int i=0;i<4;i++) for (int j=0;j<4;j++) {
    for (uint b=0;b<2;b++) if (m+8*j+c+b<s.z)
      out[(m+8*j+c+b)*s.x+n+8*i+r]=acc[i][j].thread_elements()[b]*64.f;
  }
}

// Four SIMD groups share a 64x64 output tile. Contiguous 16-byte reads replace
// the strided activation loads of the 32x32 reference.
// Loads and stores all 64 rows without checking s.z. Dispatch only for multiples of 64 rows.
// Use m5_dense_mm for partial row tiles.
kernel void m5_mm64(device const uchar4* w, device const float4* x, device float* out, constant uint4& s,
                    uint t [[thread_index_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  threadgroup half at[64*40],bt[64*40];
  uint sg=t/32, n=g.x*64, m=g.y*64;
  uint row=sg/2*32,col=sg%2*32;
  simdgroup_float8x8 acc[4][4];
  for (int i=0;i<4;i++) for (int j=0;j<4;j++) acc[i][j]=simdgroup_float8x8(0);
  uint off=t%8;
  for (uint k=0;k<s.y;k+=32) {
    #pragma unroll
    for (uint i=0;i<4;i++) {
      uint r=t/8+i*16;
      half4 weight=half4(w[((n+r)*s.y+k)/4+off])-half(112.5f);
      half4 v=half4(x[((m+r)*s.y+k)/4+off]/64.f);
      ((threadgroup half4*)at)[r*10+off]=weight;
      ((threadgroup half4*)bt)[r*10+off]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int j0=0;j0<32;j0+=8) {
      simdgroup_half8x8 a[4];
      for (int i=0;i<4;i++) simdgroup_load(a[i],bt+(row+8*i)*40+j0,40);
      for (int j=0;j<4;j++) {
        simdgroup_half8x8 b;
        simdgroup_load(b,at+(col+8*j)*40+j0,40,ulong2(0),true);
        for (int i=0;i<4;i++) simdgroup_multiply_accumulate(acc[i][j],a[i],b,acc[i][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i=0;i<4;i++) for (int j=0;j<4;j++) {
    acc[i][j].thread_elements()[0]*=64.f;
    acc[i][j].thread_elements()[1]*=64.f;
    simdgroup_store(acc[i][j],out+(m+row+8*i)*s.x+n+col+8*j,s.x);
  }
}

// Stream sixteen columns per load, keeping both subtiles in registers. X
// is already rounded to half precision by the input rotation.
inline void m5_micro16(device const uchar4* w, device const float* x, device float* out, constant uint4& s,
                     uint lane, uint2 gid) {
  uint q=lane/4;
  uint r=(q&4)+(lane/2)%4, c=(q&2)*2+(lane%2)*2;
  uint n=gid.x*32, m=gid.y*32;
  simdgroup_float8x8 acc[4][4];
  for (int i=0;i<4;i++) for (int j=0;j<4;j++) acc[i][j]=simdgroup_float8x8(0);
  for (uint k=0;k<s.y;k+=16) {
    simdgroup_half8x8 a[2][4];
    #pragma unroll
    for (int i=0;i<4;i++) {
      half4 v=half4(w[((n+i*8+r)*s.y+k)/4+c/2])-half(112.5f);
      #pragma unroll
      for(int h=0;h<2;h++) {
        a[h][i].thread_elements()[0]=v[h];
        a[h][i].thread_elements()[1]=v[h+2];
      }
    }
    #pragma unroll
    for (uint j=0;j<4;j++) {
      uint base=(m+8*j+c)*s.y+k;
      float2 u=((device const float2*)x)[(base+2*r)/2];
      float2 v=((device const float2*)x)[(base+s.y+2*r)/2];
      #pragma unroll
      for(uint h=0;h<2;h++) {
        simdgroup_half8x8 b;
        b.thread_elements()[0]=half(u[h]/64.f);
        b.thread_elements()[1]=half(v[h]/64.f);
        #pragma unroll
        for (int i=0;i<4;i++) simdgroup_multiply_accumulate(acc[i][j],a[h][i],b,acc[i][j]);
      }
    }
  }
  for (int i=0;i<4;i++) for (int j=0;j<4;j++) {
    for (uint b=0;b<2;b++) out[(m+8*j+c+b)*s.x+n+8*i+r]=acc[i][j].thread_elements()[b]*64.f;
  }
}


// Loads and stores all 32 rows without checking s.z. Dispatch only for multiples of 32 rows.
// Use m5_dense_mm for partial row tiles.
kernel void m5_mm16k(device const uchar4* w, device const float* x, device float* out, constant uint4& s,
                     uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  m5_micro16(w,x,out,s,lane,gid);
}

// An XOR transpose lets a second SIMD transform replace the remaining
// threadgroup-wide butterfly barriers. Each lane owns up to four planes.
template<uint R,uint Threads>
inline void m5_fht(device const float* x,device const uint* signs,device float* y,
                   device const uint* ids,constant uint4& s,uint tid,uint2 gid,threadgroup float* a) {
  uint base=R*gid.x, expert=s.z==2?ids[gid.y]:0;
  constexpr uint stride=R/32<32?R/32:32;
  constexpr uint planes=R/1024?R/1024:1;
  for(uint i=tid;i<R;i+=Threads) {
    uint j=base+i;
    float v=x[(s.z==1?gid.y/10:gid.y)*s.x+j];
    if((signs[(expert*s.x+j)/32]>>(j%32))&1) v=-v;
    for(uint h=1;h<32;h*=2) {
      float u=simd_shuffle_xor(v,h);
      v=(i&h)?u-v:u+v;
    }
    // XOR the low five row bits into the column. This transposes without
    // padding, keeping the 4096-element transform within 16 KiB.
    a[i^((i/32)&31)]=v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint t=tid;t<stride*32;t+=Threads) {
    uint i=(t%stride)*32+t/stride;
    float v[planes];
    for(uint j=0;j<planes;j++) {
      v[j]=a[(i^(i/32))+1024*j];
      for(uint h=1;h<stride;h*=2) {
        float u=simd_shuffle_xor(v[j],h);
        v[j]=(t&h)?u-v[j]:u+v[j];
      }
    }
    for(uint h=1;h<planes;h*=2) for(uint j=0;j<planes;j++) if(!(j&h)) {
      float u=v[j],w=v[j+h];
      v[j]=u+w;v[j+h]=u-w;
    }
    for(uint j=0;j<planes;j++){
      uint off=base+i+1024*j;
      half z=half(v[j]/64.f);
      if(s.w==0xffffffffu) ((device half*)y)[gid.y*s.x+off]=z;
      else if(s.w) ((device half*)y)[off*s.w+gid.y]=z;
      else y[gid.y*s.x+off]=float(z)*64.f;
    }
  }
}
#define M5_FHT(NAME,R,T) \
kernel void NAME(device const float* x, device const uint* signs, device float* y, \
                       device const uint* ids, constant uint4& s, uint tid [[thread_index_in_threadgroup]], \
                       uint2 gid [[threadgroup_position_in_grid]]) { \
  threadgroup float a[R]; \
  m5_fht<R,T>(x,signs,y,ids,s,tid,gid,a); \
}
M5_FHT(m5_fht256,256,256)
M5_FHT(m5_fht512,512,256)
M5_FHT(m5_fht1024,1024,256)
M5_FHT(m5_fht4096,4096,256)
M5_FHT(m5_wide512,512,512)
M5_FHT(m5_wide1024,1024,1024)
M5_FHT(m5_wide4096,4096,512)
#undef M5_FHT
