local({
# Reproduce the four figures from the archived scientific analysis inputs.
# Set NFL_INPUT_DIR, NFL_REPOSITORY_DIR and NFL_OUTPUT_DIR before sourcing.
base <- normalizePath(Sys.getenv("NFL_INPUT_DIR", unset="inputs"), winslash="/", mustWork=TRUE)
repo <- normalizePath(Sys.getenv("NFL_REPOSITORY_DIR", unset="."), winslash="/", mustWork=TRUE)
ref <- file.path(repo, "results", "figure_data")
manifest <- read.csv(file.path(repo, "metadata", "figure_input_sha256.csv"), stringsAsFactors=FALSE)
stopifnot(nrow(manifest)==15L, !anyDuplicated(manifest$source), dir.exists(ref))
out <- Sys.getenv("NFL_OUTPUT_DIR", unset=file.path(repo, "figure_output"))
if (dir.exists(out)) stop("Output directory already exists: ", out)
dir.create(out, recursive=TRUE)
figdir <- file.path(out,"Figures"); datdir <- file.path(out,"Panel_Data"); aud <- file.path(out,"Verification")
for (d in c(figdir,datdir,aud)) dir.create(d)
# SHA-256: use an already installed R implementation if available.
# Otherwise use the Windows built-in certutil ONLY for file hashing.
# The data reading, calculations and figures are all native R.
sha256 <- function(path) {
  if (!file.exists(path)) stop("File not found: ", path)
  if (requireNamespace("digest", quietly=TRUE)) {
    return(tolower(digest::digest(path, algo="sha256", file=TRUE, serialize=FALSE)))
  }
  if (requireNamespace("openssl", quietly=TRUE)) {
    con <- file(path, "rb"); on.exit(close(con))
    return(paste(as.character(openssl::sha256(con)), collapse=""))
  }
  cert <- Sys.which("certutil.exe")
  if (!nzchar(cert)) stop("SHA-256 unavailable. No digest/openssl or Windows certutil found.")
  lines <- system2(cert, c("-hashfile", shQuote(normalizePath(path, winslash="\\", mustWork=TRUE)), "SHA256"), stdout=TRUE, stderr=TRUE)
  if (!is.null(attr(lines, "status")) && attr(lines, "status") != 0) stop("SHA-256 failed: ", path)
  h <- gsub("[[:space:]]", "", lines)
  h <- h[grepl("^[0-9A-Fa-f]{64}$", h)]
  if (length(h)!=1L) stop("Could not parse SHA-256: ", path)
  tolower(h)
}
actual <- vapply(file.path(base, manifest$source), sha256, character(1), USE.NAMES=FALSE)
hash_check <- data.frame(source=manifest$source, expected_sha256=tolower(manifest$expected_sha256), actual_sha256=actual,
                         status=ifelse(actual==tolower(manifest$expected_sha256), "PASS", "FAIL"))
write.csv(hash_check, file.path(aud, "Source_Hash_Check.csv"), row.names=FALSE)
if (any(hash_check$status!="PASS")) stop("Source hash mismatch. See ", aud)
message("PASS: 15/15 figure input hashes")


checks <- data.frame(check=character(),status=character(),detail=character())
check <- function(name,ok,detail='') { ok <- isTRUE(ok); checks <<- rbind(checks,data.frame(check=name,status=if(ok) 'PASS' else 'FAIL',detail=as.character(detail))); write.csv(checks,file.path(aud,'R_Checks.csv'),row.names=FALSE); if(!ok) stop(name,': ',detail); message('PASS: ',name) }
read <- function(f) read.csv(file.path(base,f),stringsAsFactors=FALSE,check.names=FALSE)
refread <- function(f) read.csv(file.path(ref,paste0(f,'.csv')),stringsAsFactors=FALSE,check.names=FALSE)
zread <- function(f,n) { p <- file.path(base,f); entries <- unzip(p,list=TRUE)$Name; stopifnot(sum(entries==n)==1L); con <- unz(p,n,open='rt'); on.exit(close(con)); read.csv(con,stringsAsFactors=FALSE,check.names=FALSE) }
numdiff <- function(x,y) { stopifnot(length(x)==length(y),all(is.finite(x)),all(is.finite(y))); max(abs(x-y)) }
compare <- function(name,x,y,tol=2e-7) { d <- numdiff(x,y); check(name,d<=tol,sprintf('max absolute difference %.16g',d)) }
writepanel <- function(x,n) write.csv(x,file.path(datdir,paste0(n,'.csv')),row.names=FALSE)
g <- read('Phase2F2_Exposure_Results/Player_Game_Counts.csv'); dr <- read('Phase2F2_Exposure_Results/Player_Drive_Counts.csv')
raw <- do.call(rbind,lapply(c(2021,2022),function(y){x <- zread('Phase1K_Data_Freeze.zip',paste0('Primary_',y,'_native.csv')); data.frame(season=y,position=x$officialPosition,elapsed=x$elapsed_opportunity_s,intervening=x$n_intervening_defensive_snaps_same_drive,dv=x$target_delta_v_0_1s*.9144)}))
check('Frozen pair counts',nrow(raw)==25791 && sum(raw$elapsed>=30 & raw$elapsed<120)==17008 && sum(raw$intervening>0)==8207 && all(is.finite(raw$elapsed)&raw$elapsed>0),'25791 pairs; 17008 at 30-<120 s; 8207 intervening')
G <- data.frame(season=rep(2021:2022,each=2),position=rep(c('DE','OLB'),2)); labs <- paste(G$season,G$position); fills <- c('white','grey85','grey65','grey35'); ltys <- c(1,2,4,3)
get <- function(x,i) x[x$season==G$season[i] & x$position==G$position[i],,drop=FALSE]
vals <- lapply(1:4,function(i)get(g,i)$observed_rushes); drive <- lapply(1:4,function(i)get(dr,i)$observed_rushes); times <- lapply(1:4,function(i)sort(get(raw,i)$elapsed))
boxstats <- sapply(vals,function(v){q <- quantile(v,c(.1,.25,.5,.75,.9),type=7,names=FALSE); c(min(v[v>=q[1]]),q[2:4],max(v[v<=q[5]]))})
gs <- refread('Exposure_Game'); gs <- do.call(rbind,lapply(1:4,function(i)get(gs,i))); stopifnot(nrow(gs)==4)
compare('Figure 1a denominators',lengths(vals),gs$n,0)
compare('Figure 1a percentiles',as.vector(sapply(vals,quantile,probs=c(.1,.25,.5,.75,.9),type=7,names=FALSE)),as.vector(t(as.matrix(gs[,c('p10','p25','median','p75','p90')]))))
props <- sapply(drive,function(v){stopifnot(all(is.finite(v)&v>=1));100*c(mean(v<=2),mean(v>=3&v<=4),mean(v>=5))})
th <- refread('Exposure_Thresholds'); th <- do.call(rbind,lapply(1:4,function(i)get(th,i)))
compare('Figure 1b drive denominators',lengths(drive),th$drive_units,0);compare('Figure 1b grouped proportions',as.vector(props),as.vector(rbind(100*(1-th$share_ge3),100*(th$share_ge3-th$share_ge5),100*th$share_ge5)))
bi <- refread('Interval_Bins'); bi <- do.call(rbind,lapply(1:4,function(i)get(bi,i)))
compare('Figure 1c ECDF denominators',lengths(times),bi$n,0)
intervals <- sapply(times,function(v)c(mean(v<30),mean(v>=30&v<60),mean(v>=60&v<120),mean(v>=120)))
compare('Figure 1c interval distribution',as.vector(intervals),as.vector(t(as.matrix(bi[,c('lt30','from30to60','from60to120','ge120')]))))
active <- sapply(1:4,function(i)100*mean(get(raw,i)$intervening>0));compare('Figure 1d intervening participation',active,100*bi$active_share)
writepanel(cbind(G,n=lengths(vals),as.data.frame(t(boxstats))), 'F1a_Box_Statistics'); writepanel(cbind(G,n=lengths(drive),as.data.frame(t(props))), 'F1b_Drive_Proportions');writepanel(cbind(G,n=lengths(times),percentage=active),'F1d_Intervening')
# ECDF plotted from all sorted pairs; only anonymized coordinates retained locally.
writepanel(do.call(rbind,lapply(1:4,function(i)data.frame(group=labs[i],elapsed=times[[i]],cumulative=seq_along(times[[i]])/length(times[[i]])*100))),'F1c_ECDF')
bo <- read('Phase2A_Predictive_Reanalysis/Paired_Player_Bootstrap_SI.csv'); ev <- c('2021_rolling','2021_locked','2022_rolling','2022_transfer'); sel <- function(x){x <- x[x$subset=='all' & x$contrast=='M2-M1',];x[match(ev,x$evaluation),]}; bt <- sel(bo); btref <- sel(refread('Prediction_Contrasts')); stopifnot(all(bt$B==2000))
compare('Figure 2a paired bootstrap estimates and intervals',as.vector(as.matrix(bt[,c('point_delta_rmse_m_s','ci_low','ci_high')])),as.vector(as.matrix(btref[,c('point_delta_rmse_m_s','ci_low','ci_high')])))
pred <- read('Phase2A_Predictive_Reanalysis/Predictions_native.csv'); tt <- pred[pred$evaluation=='2022_transfer',];check('Figure 2b transfer denominator',nrow(tt)==13705)
cal <- do.call(rbind,lapply(c('M1','M2'),function(m){ ranks <- rank(tt[[m]],ties.method='first'); breaks <- quantile(ranks,seq(0,1,.1),type=7,names=FALSE); bins <- cut(ranks,breaks=breaks,include.lowest=TRUE,labels=FALSE)-1L; do.call(rbind,lapply(0:9,function(b){k <- bins==b;data.frame(bin=b,prediction=mean(tt[[m]][k])*.9144,observed=mean(tt$target_delta_v_0_1s[k])*.9144,n=sum(k),model=m)}))}))
cr <- refread('Calibration_Deciles'); cr <- cr[match(paste(cal$model,cal$bin),paste(cr$model,cr$bin)),]; compare('Figure 2b calibration deciles',as.vector(as.matrix(cal[,c('prediction','observed','n')])),as.vector(as.matrix(cr[,c('prediction','observed','n')])))
writepanel(bt,'F2a_Prediction_Contrasts');writepanel(cal,'F2b_Calibration')
be <- read('Phase2B2_Full_Association/Clustered_Effects.csv'); fes <- function(x){x <- x[x$cluster=='player_game' & x$term=='elapsed_60s',];x[match(c('2021','2022','pooled_common'),as.character(x$model)),]}; fe <- fes(be); fer <- fes(refread('Elapsed_Associations'))
compare('Figure 3a fixed effect estimates and intervals',as.vector(as.matrix(fe[,c('estimate_per_60s_m_s','ci_low','ci_high')])),as.vector(as.matrix(fer[,c('estimate_per_60s_m_s','ci_low','ci_high')])))
# Full-period model archives.
models <- data.frame(season=rep(2021:2022,each=2),likelihood=rep(c('Student-t','Two-piece Student-t'),2),archive=c('attempt_h63ir94h.zip','attempt_nnfy1x6a.zip','attempt_faf_e_ag.zip','attempt_h2ffv5gm.zip'))
bay <- do.call(rbind,lapply(1:4,function(i){z <- zread(models$archive[i],paste0(models$season[i],'_full_Effects.csv')); z <- z[z$term=='common_minus30_to_plus30_m_s',];stopifnot(nrow(z)==1);cbind(z,likelihood=models$likelihood[i],season=models$season[i])}))
br <- refread('Bayesian_Effects');br <- br[br$term=='common_minus30_to_plus30_m_s',];br <- br[match(paste(bay$season,bay$likelihood),paste(br$season,br$likelihood)),];compare('Figure 3b Bayesian estimates and credible intervals',as.vector(as.matrix(bay[,c('mean','lo','hi')])),as.vector(as.matrix(br[,c('mean','lo','hi')])))
writepanel(fe,'F3a_Fixed_Effects');writepanel(bay,'F3b_Bayesian_Contrasts')
rel <- zread('Phase2E_Reliability_04pl0hx8.zip','Reliability.csv');rel <- rel[rel$contrast=='deviation',]; rr <- refread('Reliability');rr <- rr[match(paste(rel$season,rel$likelihood,rel$metric),paste(rr$season,rr$likelihood,rr$metric)),];compare('Figure 4c-d reliability values',as.vector(as.matrix(rel[,c('point_estimate','posterior_median','posterior_lo','posterior_hi','n_players')])),as.vector(as.matrix(rr[,c('point_estimate','posterior_median','posterior_lo','posterior_hi','n_players')])))
early <- c('attempt_8exjlfvl.zip','attempt_enniw094.zip'); late <- c('attempt_vw7oca6i.zip','attempt_56ban55c.zip')
matched <- lapply(1:2,function(i){y <- 2020+i; a <- zread(early[i],paste0(y,'_early_Player_Slopes.csv'));b <- zread(late[i],paste0(y,'_late_Player_Slopes.csv')); stopifnot(!anyDuplicated(a$nflId),!anyDuplicated(b$nflId));u <- merge(a,b,by='nflId',suffixes=c('_early','_late'));u <- u[u$n_obs_early>=20 & u$n_obs_late>=20,];data.frame(early=u$deviation_mean_early,late=u$deviation_mean_late)})
compare('Figure 4a-b eligible players',sapply(matched,nrow),c(93,89),0)
rs <- sapply(matched,function(u)cor(u$early,u$late));rp <- rel[rel$likelihood=='Student_t' & rel$metric=='Pearson_r',];rp <- rp[match(2021:2022,rp$season),];compare('Figure 4a-b scatter correlations',rs,rp$point_estimate,1e-10)
writepanel(do.call(rbind,lapply(1:2,function(i)cbind(season=2020+i,matched[[i]]))),'F4ab_Anonymous_Slope_Pairs');writepanel(rel,'F4cd_Reliability')
# Publication figures: base R, no external libraries. Identical statistical geometry,
# not pixel-identical to Python. No identifiers or draft text are exported.
setup <- function(mf,mar=c(3.7,4.0,2.1,0.8)) par(mfrow=mf,mar=mar,mgp=c(2.15,.6,0),tcl=-.25,las=1,family='sans',cex=1,cex.axis=.92,cex.lab=1,cex.main=1,bty='l',lend=1,lwd=1)
panel <- function(label,txt) title(main=bquote(bold(.(label))~.(txt)),adj=0,line=.65,cex.main=1.02)
hinterval <- function(est,lo,hi,y,pch=16,bg='black',cap=.055){segments(lo,y,hi,y,lwd=1.1);segments(lo,y-cap,lo,y+cap,lwd=1);segments(hi,y-cap,hi,y+cap,lwd=1);points(est,y,pch=pch,bg=bg,cex=.9)}
fig1 <- function(){setup(c(2,2));bxp(list(stats=boxstats,n=lengths(vals),conf=matrix(NA_real_,2,4),out=numeric(),group=integer(),names=paste(G$season,G$position,sep='\n')),outline=FALSE,boxfill=fills,boxwex=.55,ylim=c(0,max(35,boxstats)+1),ylab='Observed rush count',medlwd=1.5,whisklty=1,xaxt='n');axis(1,at=1:4,labels=paste(G$season,G$position,sep='\n'),las=1,mgp=c(2.15,1.05,0));panel('a','Rushes per player-game')
barplot(t(props),beside=TRUE,col=fills,border='black',names.arg=c('1-2','3-4','>=5'),ylim=c(0,108),ylab='Player-game-drives (%)');legend('topright',labs,fill=fills,ncol=2,bty='n',cex=.78);panel('b','Rushes per player-game-drive')
lim <- range(unlist(times));plot(NA,xlim=lim,ylim=c(0,101),log='x',xaxt='n',xlab='Snap-to-snap interval (s; log scale)',ylab='Cumulative eligible pairs (%)');rect(30,0,120,101,col='grey92',border=NA);ticks <- c(15,30,60,120,300,600,1200);axis(1,at=ticks,labels=ticks);for(i in 1:4){v<-times[[i]];lines(c(v[1],v),c(0,seq_along(v)/length(v)*100),type='s',lty=ltys[i],lwd=1.35)};legend('bottomright',labs,lty=ltys,lwd=1.35,bty='n',ncol=2,cex=.77);panel('c','Distribution of elapsed time')
par(mar=c(3.7,5.1,2.1,1.0)); y<-barplot(rev(active),horiz=TRUE,names.arg=rev(labs),col=rev(fills),border='black',xlim=c(0,max(50,active+8)),xlab='Pairs with >=1 intervening play (%)',las=1);text(rev(active)+.8,y,sprintf('%.1f%%',rev(active)),pos=4,offset=0,cex=.86);panel('d','Intervening defensive participation')}
fig2 <- function(){setup(c(1,2),c(4.0,6.0,2.3,1.0)); yy<-4:1;plot(NA,xlim=range(c(-.026,.004,bt$ci_low-.002,bt$ci_high+.002)),ylim=c(.4,4.6),yaxt='n',xlab='M2 - M1 RMSE (m/s)',ylab='');axis(2,at=yy,labels=c('2021 rolling','2021 temporal','2022 rolling','2022 transfer'),tick=FALSE,las=1,cex.axis=.86);abline(v=0,lty=2,col='grey45');for(i in 1:4)hinterval(bt$point_delta_rmse_m_s[i],bt$ci_low[i],bt$ci_high[i],yy[i]);panel('a','Incremental predictive gain')
par(mar=c(4,4.5,2.3,1));lims<-range(c(cal$prediction,cal$observed))+c(-.12,.12);plot(NA,xlim=lims,ylim=lims,asp=1,xlab=expression('Mean predicted '*Delta*'V (m/s)'),ylab=expression('Mean observed '*Delta*'V (m/s)'));abline(a=0,b=1,lty=3,col='grey45');for(m in c('M1','M2')){q<-cal[cal$model==m,];points(q$prediction,q$observed,pch=if(m=='M1')22 else 21,bg=if(m=='M1')'white' else 'black',cex=.92)};legend('topleft',c('M1','M2','Identity'),pch=c(22,21,NA),pt.bg=c('white','black',NA),lty=c(NA,NA,3),bty='n',cex=.85);panel('b','Cross-season calibration')}
fig3 <- function(){setup(c(1,2),c(4,6.1,2.3,1));lim<-range(c(0,fe$ci_low,fe$ci_high,bay$lo,bay$hi))+c(-.006,.006);plot(NA,xlim=lim,ylim=c(.3,3.7),yaxt='n',xlab=expression(Delta*'V per 60 s (m/s)'),ylab='');axis(2,at=3:1,labels=c('2021','2022','Pooled'),tick=FALSE);abline(v=0,lty=2,col='grey45');for(i in 1:3)hinterval(fe$estimate_per_60s_m_s[i],fe$ci_low[i],fe$ci_high[i],4-i,21,if(i==2)'white' else 'black');mtext('95% CI',side=3,adj=0,line=-1.2,cex=.8);panel('a','Linear fixed effects')
par(mar=c(4,6.1,2.3,1));plot(NA,xlim=lim,ylim=c(.3,4.7),yaxt='n',xlab=expression(Delta*'V contrast (m/s)'),ylab='');axis(2,at=4:1,labels=c('2021 Student-t','2021 Two-piece','2022 Student-t','2022 Two-piece'),tick=FALSE,cex.axis=.84);abline(v=0,lty=2,col='grey45');abline(h=2.5,col='grey80');for(i in 1:4)hinterval(bay$mean[i],bay$lo[i],bay$hi[i],5-i,if(i%%2==1)22 else 23,if(i<=2)'black' else 'white');mtext('95% CrI',side=3,adj=0,line=-1.2,cex=.8);panel('b','Hierarchical models')}
fig4 <- function(){setup(c(2,2),c(3.7,4.1,2.2,.9));layout(matrix(c(1,2,3,4,5,5),nrow=3,byrow=TRUE),heights=c(1,1,.14));par(cex=1);lim<-1.15*max(abs(unlist(matched))); for(i in 1:2){u<-matched[[i]];plot(u$early,u$late,type='n',xlim=c(-lim,lim),ylim=c(-lim,lim),asp=1,xlab='Weeks 1-4 (m/s per 60 s)',ylab='Weeks 5-8 (m/s per 60 s)');abline(h=0,v=0,col='grey70');abline(a=0,b=1,lty=3,col='grey45');points(u$early,u$late,pch=21,bg=if(i==1)'grey35' else 'white',cex=.68,lwd=.85);legend('topleft',sprintf('n = %d; r = %.3f',nrow(u),rs[i]),bty='n',cex=.83);panel(letters[i],paste0(2020+i,': slope deviations'))}
for(i in 1:2){par(mar=c(3.7,6.0,2.2,.9));metric<-c('ICC3_1_consistency','sign_concordance')[i];q<-rel[rel$metric==metric,];q<-q[order(q$season,q$likelihood),];xl<-if(i==1)range(c(-.2,.3,q$posterior_lo-.03,q$posterior_hi+.03)) else range(c(.25,.75,q$posterior_lo-.02,q$posterior_hi+.02));plot(NA,xlim=xl,ylim=c(.3,4.7),yaxt='n',xlab=c('ICC(3,1)','Proportion of players')[i],ylab='');axis(2,at=4:1,labels=paste(q$season,ifelse(q$likelihood=='Student_t','Student-t','Two-piece')),tick=FALSE,cex.axis=.82);abline(v=c(0,.5)[i],lty=2,col='grey45');for(j in 1:4){hinterval(q$posterior_median[j],q$posterior_lo[j],q$posterior_hi[j],5-j+.10);points(q$point_estimate[j],5-j-.14,pch=23,bg='white',cex=.95)};panel(letters[i+2],c('Temporal consistency (ICC)','Sign concordance')[i]);}
par(mar=c(0,0,0,0));plot.new();legend('center',legend=c('Posterior median, 95% CrI','Statistic of posterior means'),pch=c(16,23),pt.bg=c('black','white'),lty=c(1,NA),horiz=TRUE,bty='n',cex=.85)}
check('Figure 1b plotting dimensions',identical(dim(t(props)),c(4L,3L)) && length(fills)==nrow(t(props)) && length(labs)==nrow(t(props)),'4 season-position groups by 3 rush-count categories')
check('R Cairo graphics',capabilities('cairo'),'Cairo required for vector PDF and LZW TIFF; no package installation')
render <- function(fun,i,w,h){stem<-file.path(figdir,paste0('Figure_',i)); cairo_pdf(paste0(stem,'.pdf'),width=w,height=h,family='sans',pointsize=9,bg='white');tryCatch(fun(),finally=dev.off());png(paste0(stem,'.png'),width=w,height=h,units='in',res=200,type='cairo',pointsize=9,bg='white');tryCatch(fun(),finally=dev.off());tiff(paste0(stem,'.tiff'),width=w,height=h,units='in',res=1200,compression='lzw',type='cairo',pointsize=9,bg='white');tryCatch(fun(),finally=dev.off());check(paste('Figure',i,'export'),all(file.info(paste0(stem,c('.pdf','.png','.tiff')))$size>0))}
render(fig1,1,7.2,6.5);render(fig2,2,7.2,3.65);render(fig3,3,7.2,4.25);render(fig4,4,7.2,7.35)
writeLines(capture.output(sessionInfo()),file.path(aud,'R_SessionInfo.txt'));


expected <- file.path(figdir, paste0(rep(paste0("Figure_", 1:4), each=3), rep(c(".png", ".pdf", ".tiff"), 4)))
stopifnot(all(file.exists(expected)), all(file.info(expected)$size>0))
fig_hash <- data.frame(file=basename(expected), bytes=file.info(expected)$size,
                       sha256=vapply(expected, sha256, character(1), USE.NAMES=FALSE))
write.csv(fig_hash, file.path(aud,"Figure_SHA256.csv"), row.names=FALSE)
message("Figure output: ", out)
})
