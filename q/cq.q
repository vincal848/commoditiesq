/ CommoditiesQ analytics in q, mirroring the Python library.
/ Load with:  \l q/cq.q
/ Checked against Python by tests/test_kdb.py::test_q_analytics_match_python,
/ which needs a licensed q (skipped otherwise).
/ q evaluates right to left: a*b+c is a*(b+c).

/ Standard normal CDF, Abramowitz & Stegun 26.2.17 (absolute error < 7.5e-8).
/ The polynomial is in Horner form: t*b1+t*b2+... = t*(b1+t*(b2+...)).
.cq.ncdf:{[x]
  t:1%1+0.2316419*abs x;
  y:((exp neg 0.5*x*x)%sqrt 2*acos -1)*t*0.31938153+t*-0.356563782+t*1.781477937+t*-1.821255978+t*1.330274429;
  $[x<0;y;1-y]}

/ Black (1976) price of an option on a forward.
/ F forward, K strike, s vol, T years, df discount factor, c 1 for a call, 0 for a put.
.cq.black76:{[F;K;s;T;df;c]
  sd:s*sqrt T;
  d1:((log F%K)+0.5*sd*sd)%sd;
  d2:d1-sd;
  $[c=1;df*(F*.cq.ncdf d1)-K*.cq.ncdf d2;df*(K*.cq.ncdf neg d2)-F*.cq.ncdf neg d1]}

/ Flat forward-curve lookup (ForwardCurve.at, method "flat"): the price of the
/ delivery period containing date d, or null in gaps and outside the curve.
/ starts, ends: sorted, non-overlapping inclusive period bounds; prices: one per period.
.cq.flat:{[starts;ends;prices;d]
  i:starts bin d;
  $[(i>=0)&d<=ends i;prices i;0n]}
