// Research-only FP64 conservative BVH. No numerical geometry predicate
// beyond the original AABB comparison; no fast-math, no solver changes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

#if defined(_WIN32)
#define MD_EXPORT extern "C" __declspec(dllexport)
#else
#define MD_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using I=std::int64_t;
struct Box { double lo[3], hi[3]; };
struct Face { Box box; I id; I vertices[3]; };
struct Node { Box box; I begin,end,left=-1,right=-1; };
inline bool overlaps(const double* lo,const double* hi,const Box& b,double t) noexcept {
 return hi[0]>=b.lo[0]-t && b.hi[0]>=lo[0]-t &&
        hi[1]>=b.lo[1]-t && b.hi[1]>=lo[1]-t &&
        hi[2]>=b.lo[2]-t && b.hi[2]>=lo[2]-t;
}
inline double center(const Face& f,int axis) noexcept {
 return 0.5*f.box.lo[axis]+0.5*f.box.hi[axis];
}
struct Tree {
 std::vector<Face> faces;
 std::vector<Node> nodes;
 I leaf;
 Tree(const double* lo,const double* hi,const I* v,I n,I l):leaf(l) {
  faces.resize(static_cast<std::size_t>(n));
  for(I i=0;i<n;++i){
   auto& f=faces[static_cast<std::size_t>(i)];f.id=i;
   for(int a=0;a<3;++a){f.box.lo[a]=lo[3*i+a];f.box.hi[a]=hi[3*i+a];f.vertices[a]=v[3*i+a];}
  }
  nodes.reserve(static_cast<std::size_t>(4*((n+l-1)/l)+1));
  build(0,n);
 }
 I build(I begin,I end) {
  Node node{}; node.begin=begin;node.end=end;
  double cmin[3],cmax[3];
  for(int a=0;a<3;++a){
   node.box.lo[a]=faces[begin].box.lo[a];node.box.hi[a]=faces[begin].box.hi[a];
   cmin[a]=cmax[a]=center(faces[begin],a);
  }
  for(I i=begin+1;i<end;++i)for(int a=0;a<3;++a){
   const auto& f=faces[i];
   node.box.lo[a]=std::min(node.box.lo[a],f.box.lo[a]);node.box.hi[a]=std::max(node.box.hi[a],f.box.hi[a]);
   const auto c=center(f,a);cmin[a]=std::min(cmin[a],c);cmax[a]=std::max(cmax[a],c);
  }
  const I id=static_cast<I>(nodes.size());nodes.push_back(node);
  if(end-begin>leaf) {
   int axis=0;for(int a=1;a<3;++a)if(cmax[a]-cmin[a]>cmax[axis]-cmin[axis])axis=a;
   const I mid=begin+(end-begin)/2;
   std::nth_element(faces.begin()+begin,faces.begin()+mid,faces.begin()+end,[axis](const Face& a,const Face& b){
    const auto x=center(a,axis), y=center(b,axis);
    return x<y || (x==y && a.id<b.id);
   });
   const I left=build(begin,mid);const I right=build(mid,end);
   nodes[id].left=left;nodes[id].right=right;
  }
  return id;
 }
};
inline bool incident(const I* e,const Face& f) noexcept {
 return e[0]==f.vertices[0]||e[0]==f.vertices[1]||e[0]==f.vertices[2]||
        e[1]==f.vertices[0]||e[1]==f.vertices[1]||e[1]==f.vertices[2];
}
}
MD_EXPORT int md_aabb_abi() noexcept { return 1; }
MD_EXPORT void* md_aabb_create(const double* lo,const double* hi,const I* vertices,I n,I leaf) noexcept {
 if(!lo||!hi||!vertices||n<1||leaf<2||leaf>128||n>std::numeric_limits<I>::max()/4)return nullptr;
 try{return new Tree(lo,hi,vertices,n,leaf);}catch(...){return nullptr;}
}
MD_EXPORT void md_aabb_destroy(void* p) noexcept { delete static_cast<Tree*>(p); }
// -1: bounded output buffer exhausted, caller must split and rerun;
// -2: invalid call or internal stack bound; fail closed, never use partial output.
MD_EXPORT I md_aabb_query(const void* ptr,const double* lo,const double* hi,const I* ev,I n,double tol,int exclude_incident,I cap,I* oi,I* oj) noexcept {
 if(!ptr||!lo||!hi||!ev||!oi||!oj||n<0||cap<1||!std::isfinite(tol)||tol<0.)return -2;
 const auto& t=*static_cast<const Tree*>(ptr);
 I written=0;
 for(I e=0;e<n;++e){
  const auto* el=lo+3*e; const auto* eh=hi+3*e; const auto* v=ev+2*e;
  const I start=written;
  std::array<I,128> stack{};std::size_t top=0;stack[top++]=0;
  while(top){
   const auto& node=t.nodes[stack[--top]];
   if(!overlaps(el,eh,node.box,tol))continue;
   if(node.left<0){
    for(I i=node.begin;i<node.end;++i){
     const auto& f=t.faces[i];
     if(exclude_incident && incident(v,f))continue;
     if(!overlaps(el,eh,f.box,tol))continue;
     if(written>=cap)return -1;
     oj[written++]=f.id;
    }
   }else{
    if(top+2>stack.size())return -2;
    stack[top++]=node.right;stack[top++]=node.left;
   }
  }
  std::sort(oj+start,oj+written);
  std::fill(oi+start,oi+written,e);
 }
 return written;
}

// Opt-in storage experiment: unchanged FP64 box predicates and traversal.
// Indexed tree never retains a borrowed pointer; callers pass the same
// immutable arrays to each synchronous query. The owned control retains copies.
namespace {
inline bool overlaps_raw(const double* lo,const double* hi,const double* flo,const double* fhi,double t) noexcept {
 return hi[0]>=flo[0]-t && fhi[0]>=lo[0]-t &&
        hi[1]>=flo[1]-t && fhi[1]>=lo[1]-t &&
        hi[2]>=flo[2]-t && fhi[2]>=lo[2]-t;
}
inline bool incident_raw(const I* e,const I* f) noexcept {
 return e[0]==f[0]||e[0]==f[1]||e[0]==f[2]||e[1]==f[0]||e[1]==f[1]||e[1]==f[2];
}
inline double center_raw(const double* lo,const double* hi,I i,int axis) noexcept {
 return 0.5*lo[3*i+axis]+0.5*hi[3*i+axis];
}
struct IndexTree {
 std::vector<I> ids;
 std::vector<Node> nodes;
 std::vector<double> owned_lo,owned_hi;
 std::vector<I> owned_vertices;
 I leaf;
 bool owned;
 IndexTree(const double* lo,const double* hi,const I* v,I n,I l,bool copy):leaf(l),owned(copy) {
  if(copy){
   owned_lo.assign(lo,lo+3*n);owned_hi.assign(hi,hi+3*n);owned_vertices.assign(v,v+3*n);
   lo=owned_lo.data();hi=owned_hi.data();
  }
  ids.resize(static_cast<std::size_t>(n));for(I i=0;i<n;++i)ids[i]=i;
  nodes.reserve(static_cast<std::size_t>(4*((n+l-1)/l)+1));
  build(0,n,lo,hi);
 }
 I build(I begin,I end,const double* lo,const double* hi) {
  Node node{};node.begin=begin;node.end=end;double cmin[3],cmax[3];
  const I first=ids[begin];
  for(int a=0;a<3;++a){node.box.lo[a]=lo[3*first+a];node.box.hi[a]=hi[3*first+a];cmin[a]=cmax[a]=center_raw(lo,hi,first,a);}
  for(I i=begin+1;i<end;++i){const I f=ids[i];for(int a=0;a<3;++a){
   node.box.lo[a]=std::min(node.box.lo[a],lo[3*f+a]);node.box.hi[a]=std::max(node.box.hi[a],hi[3*f+a]);
   const auto c=center_raw(lo,hi,f,a);cmin[a]=std::min(cmin[a],c);cmax[a]=std::max(cmax[a],c);
  }}
  const I id=static_cast<I>(nodes.size());nodes.push_back(node);
  if(end-begin>leaf){
   int axis=0;for(int a=1;a<3;++a)if(cmax[a]-cmin[a]>cmax[axis]-cmin[axis])axis=a;
   const I mid=begin+(end-begin)/2;
   std::nth_element(ids.begin()+begin,ids.begin()+mid,ids.begin()+end,[=](I a,I b){
    const auto x=center_raw(lo,hi,a,axis),y=center_raw(lo,hi,b,axis);return x<y||(x==y&&a<b);
   });
   const I left=build(begin,mid,lo,hi),right=build(mid,end,lo,hi);
   nodes[id].left=left;nodes[id].right=right;
  }
  return id;
 }
};
struct Face64 { Box box; std::uint32_t id; std::uint32_t vertices[3]; };
static_assert(sizeof(Face64)==64,"Packed face record layout must be exactly 64 bytes");
inline double center64(const Face64& f,int axis) noexcept {return 0.5*f.box.lo[axis]+0.5*f.box.hi[axis];}
inline bool incident64(const I* e,const Face64& f) noexcept {
 return e[0]==static_cast<I>(f.vertices[0])||e[0]==static_cast<I>(f.vertices[1])||e[0]==static_cast<I>(f.vertices[2])||
        e[1]==static_cast<I>(f.vertices[0])||e[1]==static_cast<I>(f.vertices[1])||e[1]==static_cast<I>(f.vertices[2]);
}
struct PackedTree {
 std::vector<Face64> faces;
 std::vector<Node> nodes;
 I leaf;
 PackedTree(const double* lo,const double* hi,const I* v,I n,I l):leaf(l) {
  faces.resize(static_cast<std::size_t>(n));
  for(I i=0;i<n;++i){auto& f=faces[i];f.id=static_cast<std::uint32_t>(i);
   for(int a=0;a<3;++a){f.box.lo[a]=lo[3*i+a];f.box.hi[a]=hi[3*i+a];f.vertices[a]=static_cast<std::uint32_t>(v[3*i+a]);}
  }
  nodes.reserve(static_cast<std::size_t>(4*((n+l-1)/l)+1));build(0,n);
 }
 // Direct materialization into packed layout from the same FP64 face point
 // tensor. Select extrema only; no arithmetic or precision conversion.
 PackedTree(const double* points,const I* v,I n,I l):leaf(l) {
  faces.resize(static_cast<std::size_t>(n));
  for(I i=0;i<n;++i){auto& f=faces[i];f.id=static_cast<std::uint32_t>(i);
   for(int a=0;a<3;++a){const double x=points[9*i+a],y=points[9*i+3+a],z=points[9*i+6+a];
    f.box.lo[a]=std::min(std::min(x,y),z);f.box.hi[a]=std::max(std::max(x,y),z);
    f.vertices[a]=static_cast<std::uint32_t>(v[3*i+a]);}
  }
  nodes.reserve(static_cast<std::size_t>(4*((n+l-1)/l)+1));build(0,n);
 }
 // No global face-point tensor: gather each triangle's original coordinates
 // once into its final record. Every FP64 extremum is an existing coordinate.
 PackedTree(const double* coords,const I* v,I n,I l,bool from_mesh):leaf(l) {
  (void)from_mesh;
  faces.resize(static_cast<std::size_t>(n));
  for(I i=0;i<n;++i){auto& f=faces[i];f.id=static_cast<std::uint32_t>(i);
   const double* x=coords+3*v[3*i];const double* y=coords+3*v[3*i+1];const double* z=coords+3*v[3*i+2];
   for(int a=0;a<3;++a){f.box.lo[a]=std::min(std::min(x[a],y[a]),z[a]);f.box.hi[a]=std::max(std::max(x[a],y[a]),z[a]);
    f.vertices[a]=static_cast<std::uint32_t>(v[3*i+a]);}
  }
  nodes.reserve(static_cast<std::size_t>(4*((n+l-1)/l)+1));build(0,n);
 }
 I build(I begin,I end){
  Node node{};node.begin=begin;node.end=end;double cmin[3],cmax[3];
  for(int a=0;a<3;++a){node.box.lo[a]=faces[begin].box.lo[a];node.box.hi[a]=faces[begin].box.hi[a];cmin[a]=cmax[a]=center64(faces[begin],a);}
  for(I i=begin+1;i<end;++i)for(int a=0;a<3;++a){const auto& f=faces[i];
   node.box.lo[a]=std::min(node.box.lo[a],f.box.lo[a]);node.box.hi[a]=std::max(node.box.hi[a],f.box.hi[a]);
   const auto c=center64(f,a);cmin[a]=std::min(cmin[a],c);cmax[a]=std::max(cmax[a],c);
  }
  const I id=static_cast<I>(nodes.size());nodes.push_back(node);
  if(end-begin>leaf){int axis=0;for(int a=1;a<3;++a)if(cmax[a]-cmin[a]>cmax[axis]-cmin[axis])axis=a;
   const I mid=begin+(end-begin)/2;
   std::nth_element(faces.begin()+begin,faces.begin()+mid,faces.begin()+end,[axis](const Face64& a,const Face64& b){
    const auto x=center64(a,axis),y=center64(b,axis);return x<y||(x==y&&a.id<b.id);
   });
   const I left=build(begin,mid),right=build(mid,end);nodes[id].left=left;nodes[id].right=right;
  }return id;
 }
};
template<class Hit>
I query_layout(const std::vector<Node>& nodes,const double* lo,const double* hi,const I* ev,I n,double tol,int exclude,I cap,I* oi,I* oj,Hit hit) noexcept {
 if(!lo||!hi||!ev||!oi||!oj||n<0||cap<1||!std::isfinite(tol)||tol<0.)return -2;
 I written=0;
 for(I e=0;e<n;++e){
  const auto* el=lo+3*e;const auto* eh=hi+3*e;const auto* v=ev+2*e;const I start=written;
  std::array<I,128> stack{};std::size_t top=0;stack[top++]=0;
  while(top){
   const auto& node=nodes[stack[--top]];
   if(!overlaps(el,eh,node.box,tol))continue;
   if(node.left<0){
    for(I i=node.begin;i<node.end;++i){const I found=hit(i,el,eh,v,tol,exclude);
     if(found<0)continue;if(written>=cap)return -1;oj[written++]=found;
    }
   }else{if(top+2>stack.size())return -2;stack[top++]=node.right;stack[top++]=node.left;}
  }
  std::sort(oj+start,oj+written);std::fill(oi+start,oi+written,e);
 }
 return written;
}
}
MD_EXPORT void* md_aabb_index_create(const double* lo,const double* hi,const I* v,I n,I leaf,int copy) noexcept {
 if(!lo||!hi||!v||n<1||leaf<2||leaf>128||n>std::numeric_limits<I>::max()/4)return nullptr;
 try{return new IndexTree(lo,hi,v,n,leaf,copy!=0);}catch(...){return nullptr;}
}
MD_EXPORT void md_aabb_index_destroy(void* p) noexcept {delete static_cast<IndexTree*>(p);}
MD_EXPORT I md_aabb_index_query(const void* ptr,const double* flo,const double* fhi,const I* fv,const double* lo,const double* hi,const I* ev,I n,double tol,int exclude,I cap,I* oi,I* oj) noexcept{
 if(!ptr||!flo||!fhi||!fv)return -2;
 const auto& t=*static_cast<const IndexTree*>(ptr);
 if(t.owned){flo=t.owned_lo.data();fhi=t.owned_hi.data();fv=t.owned_vertices.data();}
 return query_layout(t.nodes,lo,hi,ev,n,tol,exclude,cap,oi,oj,[&](I pos,const double* el,const double* eh,const I* v,double tol,int exclude)->I{
  const I i=t.ids[pos];if(exclude&&incident_raw(v,fv+3*i))return -1;
  return overlaps_raw(el,eh,flo+3*i,fhi+3*i,tol)?i:-1;
 });
}
MD_EXPORT void* md_aabb_packed_create(const double* lo,const double* hi,const I* v,I n,I leaf) noexcept{
 if(!lo||!hi||!v||n<1||n>static_cast<I>(std::numeric_limits<std::uint32_t>::max())||leaf<2||leaf>128)return nullptr;
 for(I i=0;i<3*n;++i)if(v[i]<0||v[i]>static_cast<I>(std::numeric_limits<std::uint32_t>::max()))return nullptr;
 try{return new PackedTree(lo,hi,v,n,leaf);}catch(...){return nullptr;}
}
MD_EXPORT void md_aabb_packed_destroy(void* p) noexcept {delete static_cast<PackedTree*>(p);}
MD_EXPORT I md_aabb_packed_query(const void* ptr,const double* lo,const double* hi,const I* ev,I n,double tol,int exclude,I cap,I* oi,I* oj) noexcept{
 if(!ptr)return -2;const auto& t=*static_cast<const PackedTree*>(ptr);
 return query_layout(t.nodes,lo,hi,ev,n,tol,exclude,cap,oi,oj,[&](I pos,const double* el,const double* eh,const I* v,double tol,int exclude)->I{
  const auto& f=t.faces[pos];if(exclude&&incident64(v,f))return -1;
  return overlaps(el,eh,f.box,tol)?static_cast<I>(f.id):-1;
 });
}

MD_EXPORT void* md_aabb_packed_points_create(const double* points,const I* v,I n,I leaf) noexcept{
 if(!points||!v||n<1||n>static_cast<I>(std::numeric_limits<std::uint32_t>::max())||leaf<2||leaf>128)return nullptr;
 for(I i=0;i<3*n;++i)if(v[i]<0||v[i]>static_cast<I>(std::numeric_limits<std::uint32_t>::max()))return nullptr;
 for(I i=0;i<9*n;++i)if(!std::isfinite(points[i]))return nullptr;
 try{return new PackedTree(points,v,n,leaf);}catch(...){return nullptr;}
}

MD_EXPORT void* md_aabb_packed_mesh_create(const double* coords,I n_nodes,const I* v,I n,I leaf) noexcept{
 if(!coords||!v||n<1||n>static_cast<I>(std::numeric_limits<std::uint32_t>::max())||n_nodes<1||n_nodes>std::numeric_limits<I>::max()/3||leaf<2||leaf>128)return nullptr;
 for(I i=0;i<3*n;++i)if(v[i]<0||v[i]>=n_nodes||v[i]>static_cast<I>(std::numeric_limits<std::uint32_t>::max()))return nullptr;
 for(I i=0;i<3*n_nodes;++i)if(!std::isfinite(coords[i]))return nullptr;
 try{return new PackedTree(coords,v,n,leaf,true);}catch(...){return nullptr;}
}
