/* cq -- CommoditiesQ C kernels, loaded from Python by commoditiesq/_native.py. */
#ifndef CQ_H
#define CQ_H

#ifdef _WIN32
#define CQ_API __declspec(dllexport)
#else
#define CQ_API
#endif

/* Schwartz-Smith log-spot paths, exact discretization, from pre-drawn normals.
   z1, z2: n_paths x n_steps, row-major. out: n_paths x (n_steps + 1).
   Per step: chi' = phi*chi + m_chi + l11*z1
             xi'  = xi + m_xi + l21*z1 + l22*z2
   The constants come from SchwartzSmith._step in schwartz_smith.py. */
CQ_API void cq_ss_log_paths(const double *z1, const double *z2,
                            long long n_paths, long long n_steps,
                            double chi0, double xi0,
                            double phi, double m_chi, double m_xi,
                            double l11, double l21, double l22,
                            double *out);

#endif
