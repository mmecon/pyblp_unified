// Same five directions as the fitted-law derivative. Schedule all 5*n
// independent jobs in a single queue, write differences before evicting C.
#ifndef PERTURB_PANEL
#define PERTURB_PANEL "light/panel.cpp"
#endif
#include PERTURB_PANEL
namespace gr {
struct Batch {
    const Data& a;
    const double *rows, *eps;
    double *dc, *micro;
    std::atomic<int> next{0}, error{0};
};
static void one_type(void *raw, size_t) {
    auto &b=*static_cast<Batch*>(raw);
    const auto &a=b.a;
    try {
        Data p=a;
        std::vector<double> temp(a.N);
        double result;
        p.C=temp.data();
        p.result=&result;
        p.n=1;
        for (;;) {
            int k=b.next.fetch_add(1,std::memory_order_relaxed);
            if (k>=a.n*5) break;
            int i=k/5, lane=k%5, pos=lane*a.n+i;
            p.path=a.path+i*T;
            p.draws=a.draws+i*a.N;
            p.income=a.income+i*T;
            p.weight=a.weight+i;
            double law[6];
            std::copy_n(b.rows+pos*5,5,law);
            p.rows=law;
            p.micro=b.micro+pos*T*8;
            // A retry over the full panel, if necessary, uses the caller's
            // original fallback, preserving the truncation rules.
            household(p,0,nullptr);
            double *dst=b.dc+pos*a.N;
            const double *base=a.C+i*a.N;
            double scale=b.eps[i];
            for(int j=0;j<a.N;++j)dst[j]=(temp[j]-base[j])/scale;
        }
    } catch (int code) {b.error=code;} catch (...) {b.error=11;}
}
extern "C" int gr_batch(const Data *a, const double* params, const double* eps,
                        double *d, double *micro) {
    if(!a || a->n!=1000 || a->N!=2407 || a->ix[T]!=a->N || a->jobs<1)return 9;
    Batch b{*a,params,eps,d,micro};
    dispatch_apply_f(a->jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&b,one_type);
    return b.error;
}
}
