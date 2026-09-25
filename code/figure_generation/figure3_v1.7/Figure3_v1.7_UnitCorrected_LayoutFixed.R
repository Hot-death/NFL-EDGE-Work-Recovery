# =============================================================================
# Figure 3 — Unit-corrected manuscript source, layout-fixed
# Amendment: 2026-09-25
# Layout patch: prevent annotation/reference-line overlap in Panel A and header/row overlap in Panel C.
# Native Big Data Bowl speed-derived effects converted to SI by ×0.9144.
# Historical stage outputs are not overwritten.
# =============================================================================

.get_script_dir <- function() {
  args <- commandArgs(trailingOnly=FALSE)
  hit <- grep("^--file=", args, value=TRUE)
  if (length(hit)) return(dirname(normalizePath(sub("^--file=", "", hit[1]), winslash="/", mustWork=FALSE)))
  normalizePath(getwd(), winslash="/", mustWork=FALSE)
}

SCRIPT_DIR <- .get_script_dir()
setwd(SCRIPT_DIR)
source(file.path(SCRIPT_DIR, "edge_style.R"), encoding="UTF-8")

DATA_DIR <- file.path(SCRIPT_DIR, "data")
OUT_DIR  <- file.path(SCRIPT_DIR, "output")
dir.create(OUT_DIR, showWarnings=FALSE, recursive=TRUE)

STEM <- "Figure3_v1.7_UnitCorrected_LayoutFixed"
W3 <- 174
H3 <- 118

rd <- function(f) read.csv(file.path(DATA_DIR, f), fileEncoding="UTF-8-BOM",
                           stringsAsFactors=FALSE, check.names=FALSE)
num <- function(x) suppressWarnings(as.numeric(x))

pdat <- rd("fig3a_primary_recovery.csv")
rdat <- rd("fig3b_reliability.csv")
hdat <- rd("fig3c_harmonized_recovery.csv")
meta <- rd("fig3_meta.csv")
mval <- setNames(meta$value, meta$item)

axis_map <- function(x0, x1, y, lo, hi, ticks, label) {
  map <- function(v) x0 + (v-lo)/(hi-lo)*(x1-x0)
  ln(c(x0,x1), c(y,y), col=G60)
  for (v in ticks) {
    ln(rep(map(v),2), c(y,y+0.8), col=G60)
    txt(map(v), y+1.2, fnum(v,3,TRUE), size=FS_MIN, ha="center", va="top")
  }
  txt((x0+x1)/2, y+6.0, label, size=FS_MIN, ha="center", va="top")
  map
}

draw_fig3 <- function() {
  canvas_open(W3,H3)

  # Panel A
  panel_letter(1,1,"A")
  txt(10,4,"Primary 2021 inter-rush elapsed-time contrast", size=FS_LABEL, bold=TRUE, va="top")
  txt(10,10,"Final W1–W8 hierarchical Student-t refit", size=FS_MIN, col=G60, va="top")

  A0<-16; A1<-94; AY<-38
  amap <- axis_map(A0,A1,AY+16,-0.01,0.07,c(0,0.02,0.04,0.06),
                   "P75\u{2212}P25 contrast in \u{0394}V0\u{2013}1s (m\u{00b7}s\u{207b}\u{00b9})")
  e<-num(pdat$estimate[1]); lo<-num(pdat$lower[1]); hi<-num(pdat$upper[1])
  # Start the zero reference line below the annotation block so it cannot run through text.
  ln(rep(amap(0),2), c(34.5,AY+16), col=G30, lty=LTY_DOT)
  ln(c(amap(lo),amap(hi)), c(AY,AY), col=INFER, lw=LW_STRONG)
  sqr(amap(e),AY,1.2,fill=INFER,col=INFER,lw=LW_BASE)
  txt(A0,20,pdat$label[1], bold=TRUE)
  txt(A0,26,finterval(e,lo,hi,"CrI",4,TRUE), col=INFER)
  txt(A0,31,paste0("n = ",pdat$n_pairs[1]," pairs; ",pdat$n_players[1],
                   " players; ",pdat$n_games[1]," games"),
      size=FS_MIN,col=G60)

  # Panel B
  panel_letter(103,1,"B")
  txt(112,4,"Half-season individual-slope reliability", size=FS_LABEL, bold=TRUE, va="top")
  txt(112,10,paste0("Players with \u{2265}20 observations/half: n = ",mval[["reliability_n_players"]]),
      size=FS_MIN,col=G60,va="top")

  B0<-123; B1<-168; BYax<-43
  bmap<-axis_map(B0,B1,BYax,-0.20,0.40,c(-0.2,0,0.2,0.4),"Reliability coefficient")
  ln(rep(bmap(0),2), c(18,BYax), col=G30, lty=LTY_DOT)
  bys<-c(27,38)
  for(i in seq_len(nrow(rdat))){
    e<-num(rdat$estimate[i]); lo<-num(rdat$lower[i]); hi<-num(rdat$upper[i])
    txt(B0-3,bys[i],rdat$metric[i],ha="right")
    ln(c(bmap(lo),bmap(hi)),rep(bys[i],2),col=G70,lw=LW_STRONG)
    circ(bmap(e),bys[i],0.9,fill="white",col=ACCENT,lw=LW_BASE)
  }
  txt(112,54,paste0("Sign concordance: ",sprintf("%.1f",100*num(mval[["sign_concordance"]])),"%"),
      size=FS_BASE)
  txt(112,60,paste0(mval[["players_supported_both_halves"]],
                    "/93 had interval support in either half"),
      size=FS_MIN,col=G60)
  txt(112,65,"(95% player-specific slope interval excluding 0)",
      size=FS_MIN,col=G60)

  ln(c(4,W3-2),c(70,70),col=G20)

  # Panel C
  panel_letter(1,72,"C")
  txt(10,74.5,"Cross-season harmonized elapsed-time contrasts", size=FS_LABEL, bold=TRUE, va="top")
  txt(10,80.0,"Separate frequentist estimands; not interchangeable with Panel A",
      size=FS_MIN,col=G60,italic=TRUE,va="top")

  # Dedicated header zone above the forest rows; this prevents the first row from
  # colliding with the title/subtitle at journal-scale rendering.
  C0<-94; C1<-137; Caxis<-106
  vals<-c(num(hdat$lower),num(hdat$upper),0)
  clo<-min(vals)-0.004; chi<-max(vals)+0.004
  cmap<-axis_map(C0,C1,Caxis,clo,chi,c(0,0.01,0.02,0.03,0.04),
                 "P75\u{2212}P25 / IQR contrast (m\u{00b7}s\u{207b}\u{00b9})")
  # Keep the zero reference line inside the plotting region only.
  ln(rep(cmap(0),2),c(84,Caxis),col=G30,lty=LTY_DOT)
  ys<-c(87,94,101)
  cols<-c(ACCENT,G70,INK)
  pchs<-c("circle","circle","square")
  for(i in seq_len(nrow(hdat))){
    e<-num(hdat$estimate[i]); lo<-num(hdat$lower[i]); hi<-num(hdat$upper[i])
    txt(C0-5,ys[i],hdat$layer[i],ha="right",col=cols[i])
    ln(c(cmap(lo),cmap(hi)),rep(ys[i],2),col=cols[i],lw=LW_STRONG)
    if(pchs[i]=="square") sqr(cmap(e),ys[i],0.85,fill="white",col=cols[i],lw=LW_BASE)
    else circ(cmap(e),ys[i],0.85,fill="white",col=cols[i],lw=LW_BASE)
    txt(172,ys[i],paste0(fnum(e,4,TRUE)," [",frange(lo,hi,4,TRUE),"]"),
        size=FS_MIN,col=cols[i],ha="right")
  }

  canvas_close()
}

export_figure(draw_fig3,STEM,W3,H3,outdir=OUT_DIR,tiff_dpi=1200)
