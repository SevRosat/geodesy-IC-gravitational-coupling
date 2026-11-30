clear; clc; format long;
%==========================================================================
%        BAYESIAN INVERSION OF THE IC DIFFERENTIAL ROTATION - MCMC
%                                   S. Rosat
%     MCMC version (Nov. 2026): adaptive random-walk Metropolis-Hastings
%     (Haario et al. 2001, adaptation frozen after burn-in), several chains,
%     convergence diagnostics (split R-hat, ESS), posterior credible
%     intervals and posterior-predictive bands.
%==========================================================================
% Parameters : dh (topo ICB), Gamma (gravitational coupling), tau (visco)
% ATTENTION : S22 model depends only on dh/Gamma and tau,
% dh and Gamma are then non separable without independent a priori.
%
% Sampling space : z = [log10(dh), log10(Gamma), tau]
%   In this space the (dh,Gamma) ridge is a straight line
%   log10(Gamma) = log10(dh) - q, which the adaptive Gaussian proposal
%   follows efficiently. The prior is still defined on dh (see prior_dh):
%   'uniform'    : flat on dh in [dhmin,dhmax] (same as the grid version);
%                  Jacobian term log(dh) = z(1)*ln(10) added to the log-prior
%   'loguniform' : flat on log10(dh)
%   Priors on log10(Gamma) and tau are flat within their bounds (as in the grid).
%==========================================================================
Cm    = 7.129e37;   % kg.m2
icorr = 1;          % 1 : S22 corrected from ISBA hydrology
sigma_n = [];       % standard deviation of SLR series (ierr = 0 only)
ierr  = 2;          % data errors in the likelihood:
                    %   0 : constant sigma (sigma_n, or std(s22) if empty)
                    %   1 : sigma_i = e_i, error bars of the series taken at face value
                    %   2 : sigma_i = s*e_i, e_i give the relative weights and the
                    %       scale factor s is unknown and marginalized analytically
                    %       (Jeffreys prior 1/s) -> robust if errors are under/over-estimated
fcorr = 1;          % correction for residual correlation: Neff = fcorr*N
                    % (1 = independent monthly data; e.g. ~1/3 if residuals are
                    % correlated over ~3 months). NB: was used but not defined
                    % in the grid version.
prior_dh = 'uniform';   % 'uniform' (flat on dh) or 'loguniform' (flat on log10 dh)

% Prior bounds (same as the grid version)
dh_lim  = [10 100];     % m
x_lim   = [18 23];      % log10(Gamma), Gamma in N.m
tau_lim = [0.1 20];     % yr

% MCMC settings
rng(42);                % reproducibility
nchains = 4;            % independent chains (overdispersed starts) -> R-hat
nIter   = 60000;        % iterations per chain (burn-in included)
nBurn   = 20000;        % burn-in (adaptation active only here, then discarded)
nAdapt  = 500;          % covariance / scale update every nAdapt iterations
thin    = 10;           % thinning of the stored post-burn-in samples
accTarget = 0.25;       % target acceptance rate (optimal ~0.23-0.33 in 3D)
nPilot  = 4000;         % random prior draws used to pick starting points
nPred   = 400;          % posterior draws for the predictive bands

%% S22 ---------------------------------------------------------------------
cfile = 'cs22_ts_errors.nc';
sname = 's22_filt_igg_slr_hydrid';
% sname = 's22_igg_slr_upwr';
% sname = 's22_filt_igg_slr_doris';
% sname = 's22_filt_grace_csr';
s22_n = double(ncread(cfile,sname));  s22_n = s22_n(:);
info_nc = ncinfo(cfile);
if any(strcmp({info_nc.Variables.Name},['e' sname]))
    e22_n = double(ncread(cfile,['e' sname]));  e22_n = e22_n(:);
elseif ierr > 0
    error('No error variable e%s in %s: use ierr = 0',sname,cfile);
else
    e22_n = nan(size(s22_n));
end
if icorr==1
    % ISBA has no error estimate: the error of the corrected series is that of SLR
    s22_n = s22_n - double(reshape(ncread(cfile,'s22_filt_isba'),[],1));
end
t22 = nc_time(cfile,'time_monthly');  t22 = t22(:);
ok  = ~isnan(s22_n);
if ierr > 0, ok = ok & ~isnan(e22_n) & e22_n > 0; end
s22 = s22_n(ok);  e22 = e22_n(ok);  t22 = t22(ok);

%% LOD (excitation chi_z corrected from AOHSl, in ms) ------------------------
filename = 'Chiz1976-2026_AOHSlcorr.txt';
D    = readmatrix(filename,'FileType','text','NumHeaderLines',3);
chiz = D(:,5);                                         % ms
mjd  = D(:,2);
tL   = datetime(mjd,'ConvertFrom','mjd');              % MJD

dt   = 86400;
fs   = 365.25;
Tfi  = 3;  norder = 3;
[b,a] = butter(norder, (1/Tfi)/(fs/2), 'low');
Lf   = filtfilt(b,a,chiz)/1000;                        % s

K      = 2*pi/86400^2*Cm;
KL     = -K*Lf;
torque = -K*gradient(Lf, dt);                          % N.m

A = interp1(tL, torque, t22);
B = interp1(tL, KL,     t22);                          % N.m (to be divided by tau in years)

% keep only epochs covered by the LOD series (interp1 -> NaN outside)
okL = ~isnan(A) & ~isnan(B);
if any(~okL)
    fprintf('%d S22 epochs outside the LOD time span removed\n', sum(~okL));
end
s22 = s22(okL); e22 = e22(okL); t22 = t22(okL); A = A(okL); B = B(okL);

tyr  = days(t22 - t22(1))/365.25;                      % yr since first epoch
tdec = decyear(t22);                                   % calendar decimal year

N = numel(s22);
if isempty(sigma_n), sigma = std(s22); else, sigma = sigma_n; end
switch ierr
    case 0, w = ones(N,1)/sigma^2;
    case {1,2}, w = 1./e22.^2;
    otherwise, error('ierr must be 0, 1 or 2');
end
fprintf('N = %d data, mean error = %.2e, std(S22) = %.2e\n', N, sqrt(mean(e22.^2)), std(s22));

%% Data / settings structure for the likelihood -----------------------------
dat.s22 = s22;  dat.w = w;  dat.A = A;  dat.B = B;  dat.tyr = tyr;
dat.ierr = ierr;  dat.fcorr = fcorr;  dat.N = N;  dat.prior_dh = prior_dh;
dat.lb = [log10(dh_lim(1)) x_lim(1) tau_lim(1)];
dat.ub = [log10(dh_lim(2)) x_lim(2) tau_lim(2)];
d  = 3;
lb = dat.lb;  ub = dat.ub;

%% Starting points: best pilot draws, chosen at random among the top 2 % ----
Zp  = lb + (ub-lb).*rand(nPilot,d);
LPp = zeros(nPilot,1);
for k = 1:nPilot, LPp(k) = logpost(Zp(k,:),dat); end
[~,is] = sort(LPp,'descend');
top = is(1:max(nchains, round(0.02*nPilot)));
z0  = Zp(top(randperm(numel(top),nchains)),:);

%% Adaptive Metropolis-Hastings ---------------------------------------------
Z    = zeros(nIter,d,nchains);       % chains in sampling space
LL   = zeros(nIter,nchains);         % log-likelihood
CH2  = zeros(nIter,nchains);         % weighted misfit chi2
accB = zeros(nchains,1);  accP = zeros(nchains,1);
C0   = diag(((ub-lb)/50).^2);        % initial proposal covariance

tic
for c = 1:nchains                    % 'parfor' possible (Parallel Toolbox)
    z = z0(c,:);
    [lp,ll,ch] = logpost(z,dat);
    C   = C0;  lam = 1;
    Lc  = chol((2.38^2/d)*C,'lower');
    nacc = 0;  nacc_win = 0;
    for it = 1:nIter
        zp = z + (Lc*randn(d,1)).';
        [lpp,llp,chp] = logpost(zp,dat);
        if log(rand) < lpp - lp                      % MH acceptance (symmetric proposal)
            z = zp; lp = lpp; ll = llp; ch = chp;
            nacc = nacc + 1;  nacc_win = nacc_win + 1;
        end
        Z(it,:,c) = z;  LL(it,c) = ll;  CH2(it,c) = ch;

        % adaptation (burn-in only -> the post-burn-in chain is a valid MH chain)
        if it <= nBurn && mod(it,nAdapt) == 0
            lam = lam*exp(nacc_win/nAdapt - accTarget);      % tune global scale
            nacc_win = 0;
            if it >= 2*nAdapt
                C = cov(Z(floor(it/2):it,:,c)) + 1e-12*diag((ub-lb).^2);
            end
            [Lt,flag] = chol((lam*2.38)^2/d*C,'lower');
            if flag == 0, Lc = Lt; end
        end
        if it == nBurn, accB(c) = nacc/nBurn; nacc = 0; end
    end
    accP(c) = nacc/(nIter-nBurn);
    fprintf('chain %d: acceptance burn-in = %.2f, sampling = %.2f\n', c, accB(c), accP(c));
end
toc

%% Post-processing ------------------------------------------------------------
keep = nBurn+1:thin:nIter;
Zk   = Z(keep,:,:);                                     % nk x d x nchains
nk   = numel(keep);
S    = reshape(permute(Zk,[1 3 2]),[],d);               % pooled samples
LLs  = reshape(LL(keep,:),[],1);
CHs  = reshape(CH2(keep,:),[],1);

dh_s  = 10.^S(:,1);
x_s   = S(:,2);
tau_s = S(:,3);
q_s   = S(:,1) - S(:,2);                                % log10(dh/Gamma)
P     = [dh_s x_s tau_s q_s];
pnames = {'dh (m)','log10(Gamma)','tau (yr)','log10(dh/Gamma)'};

% Convergence diagnostics (on post-burn-in chains, unthinned)
Zpost = Z(nBurn+1:end,:,:);
Qpost = squeeze(Zpost(:,1,:) - Zpost(:,2,:));
Rh  = zeros(1,4);  ESS = zeros(1,4);
for p = 1:4
    if p <= 3, X = squeeze(Zpost(:,p,:)); else, X = Qpost; end
    Rh(p) = rhat_split(X);
    for c = 1:nchains, ESS(p) = ESS(p) + ess_geyer(X(:,c)); end
end

% MAP: best sample, then refined by Nelder-Mead.
% With flat priors on (dh, log10Gamma, tau) the MAP is the max of logL,
% as in the grid version (the Jacobian of the sampling space is not included).
[~,imax] = max(LLs);
negL  = @(z) -loglik_only(z,dat);
zmap  = fminsearch(negL, S(imax,:), optimset('Display','off','TolX',1e-10,'TolFun',1e-10,'MaxFunEvals',5000));
if negL(zmap) > -LLs(imax), zmap = S(imax,:); end
[~,~,chi2_map] = logpost(zmap,dat);
dh_map  = 10^zmap(1);  x_map = zmap(2);  gamma_map = 10^x_map;
tau_map = zmap(3);     q_map = zmap(1) - zmap(2);
pmap    = [dh_map x_map tau_map q_map];

% Posterior statistics
pm  = mean(P,1);  ps = std(P,0,1);
Qt  = qtl(P,[0.025 0.16 0.5 0.84 0.975]);               % 5 x 4

chi2_min = chi2_map;
s22w   = sum(w.*s22)/sum(w);
chi2_0 = sum(w.*(s22-s22w).^2);
Neff   = fcorr*N;

fprintf('\nVariance reduction at MAP : %.1f %%\n', 100*(1-chi2_min/chi2_0));
if ierr == 1
    fprintf('Reduced chi2 at MAP : %.2f  (>>1 : error bars too small, try ierr = 2)\n', ...
        fcorr*chi2_min/(Neff-3));
elseif ierr == 2
    fprintf('Error scale factor at MAP : s = %.2f\n', sqrt(chi2_min/(N-3)));
end

fprintf('\n------------------------------ MCMC posterior ------------------------------\n');
fprintf('%-16s %10s %10s %10s %21s %21s %6s %7s\n','parameter','MAP','mean','std', ...
    '68% CI [16,84]','95% CI [2.5,97.5]','R-hat','ESS');
for p = 1:4
    fprintf('%-16s %10.3g %10.3g %10.3g   [%8.3g,%8.3g]   [%8.3g,%8.3g] %6.3f %7.0f\n', ...
        pnames{p}, pmap(p), pm(p), ps(p), Qt(2,p), Qt(4,p), Qt(1,p), Qt(5,p), Rh(p), ESS(p));
end
fprintf('Gamma: MAP = %.2e N.m, 68%% CI [%.2e, %.2e]\n', gamma_map, 10^Qt(2,2), 10^Qt(4,2));
fprintf('NB: dh and Gamma are not constrained separately; log10(dh/Gamma) is the resolved parameter.\n');
if any(Rh > 1.05)
    fprintf('WARNING: R-hat > 1.05 -> chains not converged, increase nIter/nBurn\n');
end
if any(ESS(3:4) < 400)
    fprintf('WARNING: low ESS on tau or q -> increase nIter\n');
end
% posterior mass piled against a prior bound
bnd = [dh_lim; x_lim; tau_lim];
for p = 1:3
    tol = 0.01*diff(bnd(p,:));
    if Qt(1,p) - bnd(p,1) < tol || bnd(p,2) - Qt(5,p) < tol
        fprintf('WARNING: posterior of %s truncated by its prior bound\n', pnames{p});
    end
end
fprintf('----------------------------------------------------------------------------\n\n');

%% Posterior predictive (model curves for random posterior draws) ------------
ip   = randperm(size(S,1), min(nPred,size(S,1)));
S22m = zeros(N,numel(ip));  PHI = S22m;  ALP = S22m;  OMG = S22m;
for k = 1:numel(ip)
    th = [10^S(ip(k),1) S(ip(k),2) S(ip(k),3)];
    [S22m(:,k),ALP(:,k),PHI(:,k)] = fwd(th,dat);
    OMG(:,k) = gradient(PHI(:,k),tyr);
end
bandq = @(M) qtl(M.',[0.025 0.16 0.84 0.975]).';         % N x 4

[s22_map,alpha_map,phi_map] = fwd([dh_map x_map tau_map],dat);
omega_map = gradient(phi_map,tyr);                       % rad/yr
res_map   = s22 - s22_map;
switch ierr
    case 0, sig_plot = sigma*ones(N,1);
    case 1, sig_plot = e22;
    case 2, sig_plot = sqrt(chi2_map/(N-3))*e22;
end

%% Figures --------------------------------------------------------------------
set(groot,'defaultTextInterpreter','latex');
set(groot,'defaultAxesTickLabelInterpreter','latex');
cc = lines(nchains);

% Traces
figure
lab = {'$\delta h$ (m)','$\log_{10}\Gamma$','$\tau$ (yr)','$\log L$'};
for p = 1:4
    subplot(4,1,p); hold on
    for c = 1:nchains
        if p == 1, y = 10.^Z(:,1,c); elseif p == 4, y = LL(:,c); else, y = Z(:,p,c); end
        plot(1:thin:nIter, y(1:thin:end), 'Color', cc(c,:))
    end
    xline(nBurn,'k--'); ylabel(lab{p}); box on
    if p == 4, ylim([max(LL(:))-30, max(LL(:))+2]); xlabel('iteration'); end
end
sgtitle('MCMC traces (dashed: end of burn-in / adaptation)')

% Corner plot (dh, log10 Gamma, tau)
figure
lim = [dh_lim; x_lim; tau_lim];
for i = 1:3
    for j = 1:i
        subplot(3,3,(i-1)*3+j)
        if i == j
            histogram(P(:,i),60,'Normalization','pdf','EdgeColor','none','FaceColor',[.5 .5 .5]); hold on
            yl = ylim;
            plot(pmap(i)*[1 1],yl,'r-','LineWidth',1.5)
            plot(pm(i)*[1 1],yl,'k--')
            plot([Qt(2,i) Qt(2,i) NaN Qt(4,i) Qt(4,i)],[yl NaN yl],'r:')
            xlim(lim(i,:))
        else
            ex = linspace(lim(j,1),lim(j,2),61);  ey = linspace(lim(i,1),lim(i,2),61);
            Hc = histcounts2(P(:,j),P(:,i),ex,ey);
            imagesc(ex,ey,Hc.'); axis xy; hold on
            if j == 1 && i == 2                  % (dh, log10 Gamma): ridge q = const
                dd = linspace(dh_lim(1),dh_lim(2),200);
                plot(dd, log10(dd) - q_map,   'w--','LineWidth',1)
                plot(dd, log10(dd) - Qt(2,4), 'w:','LineWidth',0.8)
                plot(dd, log10(dd) - Qt(4,4), 'w:','LineWidth',0.8)
                ylim(x_lim)
            end
            plot(pmap(j),pmap(i),'r+','MarkerSize',10,'LineWidth',1.5)
            plot(pm(j),pm(i),'wo','MarkerSize',6)
        end
        if i == 3, xlabel(lab{j}); end
        if j == 1 && i > 1, ylabel(lab{i}); end
    end
end
sgtitle('Posterior (red +: MAP, white o: mean, dashed: ridge $\delta h/\Gamma$ at MAP)')

% 1D marginals of the physically meaningful quantities
figure
subplot(1,3,1)
histogram(10.^x_s, logspace(x_lim(1),x_lim(2),60),'Normalization','pdf','EdgeColor','none'); hold on
set(gca,'XScale','log'); yl = ylim;
plot(gamma_map*[1 1],yl,'r-','LineWidth',1.5); plot(10^pm(2)*[1 1],yl,'k--')
plot(10.^[Qt(2,2) Qt(2,2) NaN Qt(4,2) Qt(4,2)],[yl NaN yl],'r:')
xlabel('$\Gamma$ (N.m)'); axis square; title('(a)')
subplot(1,3,2)
histogram(tau_s,60,'Normalization','pdf','EdgeColor','none'); hold on; yl = ylim;
plot(tau_map*[1 1],yl,'r-','LineWidth',1.5); plot(pm(3)*[1 1],yl,'k--')
plot([Qt(2,3) Qt(2,3) NaN Qt(4,3) Qt(4,3)],[yl NaN yl],'r:')
xlabel('$\tau$ (yr)'); axis square; title('(b)')
subplot(1,3,3)
histogram(q_s,60,'Normalization','pdf','EdgeColor','none'); hold on; yl = ylim;
plot(q_map*[1 1],yl,'r-','LineWidth',1.5); plot(pm(4)*[1 1],yl,'k--')
plot([Qt(2,4) Qt(2,4) NaN Qt(4,4) Qt(4,4)],[yl NaN yl],'r:')
xlabel('$\log_{10}(\delta h/\Gamma)$'); axis square; title('(c)')
legend('posterior','MAP','mean','68\% CI','Interpreter','latex','Location','best')

% Data fit with posterior-predictive bands
Bs = bandq(S22m);
figure
subplot(3,1,1:2); hold on
band(tdec, Bs(:,1), Bs(:,4), [1 .8 .8]);
band(tdec, Bs(:,2), Bs(:,3), [1 .6 .6]);
errorbar(tdec, s22, sig_plot, '.', 'Color', [0.6 0.6 0.6], 'CapSize', 0);
plot(tdec, s22, 'k.')
plot(tdec, s22_map, 'r', 'LineWidth', 1.5)
ylabel('$S_{22}$'); grid on; box on; title('(a)')
legend('95\% band','68\% band','data $\pm\sigma$','data', ...
    sprintf('MAP: $\\tau$=%.1f$^{+%.1f}_{-%.1f}$ yr, $\\log_{10}(\\delta h/\\Gamma)$=%.2f$^{+%.2f}_{-%.2f}$', ...
    tau_map, Qt(4,3)-tau_map, tau_map-Qt(2,3), q_map, Qt(4,4)-q_map, q_map-Qt(2,4)), ...
    'Interpreter','latex','Location','best')
subplot(3,1,3)
plot(tdec, res_map, 'k.-'); hold on
plot(tdec, sig_plot, 'r:', tdec, -sig_plot, 'r:')
ylabel('residual'); xlabel('year'); grid on; title('(b)')

% Yang & Song (2023, Nat. Geosci., doi:10.1038/s41561-022-01112-z) -----------
% Schematic sinusoidal version of their multidecadal oscillation:
% differential rotation rate vanishing at the turning points of the early
% 1970s and ~2009 (pause), period P = 2*(t2-t1) ~ 7 decades, amplitude set so
% that the mean rate over 1991-2010 is 0.127 deg/yr (Yang & Song 2022, GRL).
ys.t1 = 1972;  ys.t2 = 2009;  ys.P = 2*(ys.t2 - ys.t1);   % yr
ys.Om_ref = 0.127;  ys.win = [1991 2010];  ys.tz = 2000;  % deg/yr, yr, yr
f_ys  = @(t) sin(2*pi*(t - ys.t1)/ys.P);
tw_ys = linspace(ys.win(1), ys.win(2), 1000);
ys.Oma = ys.Om_ref/mean(f_ys(tw_ys));
Om_ys  = @(t) ys.Oma*f_ys(t);                              % deg/yr
fprintf('Yang & Song (2023), schematic: rate amplitude %.3f deg/yr, period %d yr\n', ys.Oma, ys.P);
ys_omega = Om_ys(tdec);              % evaluated at calendar years (not tyr)
temp = load("ICangle_from_seismology1995-2020_YangSong2023.txt");
tsismo   = temp(:,1);                % decimal year
phisismo = temp(:,2);                % deg

% Rotation of the IC: MAP + posterior bands
r2d = 180/pi;
Bp = bandq(PHI)*r2d;  Ba = bandq(ALP)*r2d;  Bo = bandq(OMG)*r2d;
figure
subplot(3,1,1); hold on
band(tdec, Bp(:,1), Bp(:,4), [.85 .85 .85]); band(tdec, Bp(:,2), Bp(:,3), [.7 .7 .7]);
plot(tdec, phi_map*r2d, 'k', 'LineWidth', 1.2)
plot(tsismo, phisismo, 'r-', 'LineWidth', 2)
ylabel('$\phi$ ($^\circ$)'); grid on; box on
title(sprintf('IC differential rotation at MAP ($\\tau$ = %.1f yr, $\\log_{10}(\\delta h/\\Gamma)$ = %.2f), 68/95\\%% bands', tau_map, q_map))
subplot(3,1,2); hold on
band(tdec, Ba(:,1), Ba(:,4), [.85 .85 .85]); band(tdec, Ba(:,2), Ba(:,3), [.7 .7 .7]);
plot(tdec, alpha_map*r2d, 'k', 'LineWidth', 1.2)
ylabel('$\alpha$ ($^\circ$)'); grid on; box on
subplot(3,1,3); hold on
band(tdec, Bo(:,1), Bo(:,4), [.85 .85 .85]); band(tdec, Bo(:,2), Bo(:,3), [.7 .7 .7]);
plot(tdec, omega_map*r2d, 'k', 'LineWidth', 1.2)
plot(tdec, ys_omega, 'r-', 'LineWidth', 2)
xlabel('year'); ylabel('$\Omega$ ($^\circ$/yr)'); grid on; box on

%% Local functions ------------------------------------------------------------
function [s22m, alpha, phi] = fwd(th, d)
% forward model, th = [dh (m), log10(Gamma), tau (yr)]
gam   = 10^th(2);  tau = th(3);
phi   = (d.A + d.B/tau/365.25/86400)/gam;                       % rad
alpha = phi + (d.A(1)/gam - phi(1)).*exp(-d.tyr/tau);           % rad
s22m  = 1e-11*alpha*th(1);
end

function [lp, ll, chi2] = logpost(z, d)
% log-posterior in sampling space z = [log10(dh), log10(Gamma), tau]
if any(z < d.lb | z > d.ub), lp = -inf; ll = -inf; chi2 = inf; return; end
th   = [10^z(1) z(2) z(3)];
r    = d.s22 - fwd(th,d);
chi2 = sum(d.w.*r.^2);
if d.ierr < 2
    ll = -0.5*d.fcorr*chi2;
else
    % int s^-Neff exp(-fcorr*chi2/(2 s^2)) ds/s  propto  chi2^(-Neff/2)
    ll = -0.5*d.fcorr*d.N*log(chi2);
end
switch d.prior_dh
    case 'uniform',    lpr = z(1)*log(10);   % Jacobian |d dh / d log10 dh| (up to a constant)
    case 'loguniform', lpr = 0;
    otherwise, error('prior_dh must be ''uniform'' or ''loguniform''');
end
lp = ll + lpr;
end

function ll = loglik_only(z, d)
[~,ll] = logpost(z,d);
end

function R = rhat_split(X)
% split-R-hat (Gelman et al. 2013); X: n x m (iterations x chains)
n = floor(size(X,1)/2);
X = [X(1:n,:), X(n+1:2*n,:)];
W  = mean(var(X,0,1));
Bn = n*var(mean(X,1));
R  = sqrt(((n-1)/n*W + Bn/n)/W);
end

function ess = ess_geyer(x)
% effective sample size, Geyer's initial positive sequence estimator
x = x(:) - mean(x);  n = numel(x);
if all(x == 0), ess = NaN; return; end
f  = fft(x, 2^nextpow2(2*n));
ac = real(ifft(f.*conj(f)));  ac = ac(1:n)/ac(1);
tint = -1;  k = 0;
while 2*k+2 <= n
    g = ac(2*k+1) + ac(2*k+2);
    if g < 0, break; end
    tint = tint + 2*g;  k = k + 1;
end
ess = n/tint;
end

function v = qtl(X, p)
% quantiles of the columns of X (linear interpolation), no toolbox needed
X   = sort(X,1);  n = size(X,1);
pos = 1 + (n-1)*p(:);
lo  = floor(pos);  hi = ceil(pos);  f = pos - lo;
v   = X(lo,:).*(1-f) + X(hi,:).*f;
end

function band(t, lo, hi, col)
t = t(:); lo = lo(:); hi = hi(:);
fill([t; flipud(t)], [lo; flipud(hi)], col, 'EdgeColor','none');
end

function y = decyear(t)
yr = year(t);
y  = yr + (t - datetime(yr,1,1))./(datetime(yr+1,1,1) - datetime(yr,1,1));
end

function t = nc_time(cfile,var)
% netCDF time variable -> datetime, using its 'units' attribute
t = double(ncread(cfile,var));
u = strtrim(ncreadatt(cfile,var,'units'));
parts = strsplit(u);
unit  = lower(parts{1});
ref   = strjoin(parts(3:end),' ');
fmts  = {'yyyy-MM-dd HH:mm:ss','yyyy-MM-dd HH:mm:ss.S','yyyy-MM-dd HH:mm','yyyy-MM-dd'};
t0 = NaT;
for f = 1:numel(fmts)
    try
        t0 = datetime(ref,'InputFormat',fmts{f});
        break
    catch
    end
end
if isnat(t0), error('Cannot parse time reference "%s" of %s',ref,var); end
switch unit
    case {'days','day'},       t = t0 + days(t);
    case {'hours','hour'},     t = t0 + hours(t);
    case {'minutes','minute'}, t = t0 + minutes(t);
    case {'seconds','second'}, t = t0 + seconds(t);
    otherwise, error('Unknown time unit "%s" for %s',unit,var);
end
end
