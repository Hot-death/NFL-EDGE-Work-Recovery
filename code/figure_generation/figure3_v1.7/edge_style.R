# =============================================================================
# edge_style.R — frozen visual system for the NFL EDGE manuscript figures
# Base R only (grid + grDevices). Optional: svglite (editable-text SVG),
# ragg (TIFF/PNG). Everything is drawn on a millimetre canvas whose origin is
# the TOP-LEFT corner of the figure, so coordinates read like a page layout.
# =============================================================================

library(grid)

# ---- typography (pt) --------------------------------------------------------
FONT     <- "Arial"
FS_PANEL <- 10.5   # panel letters, bold
FS_LABEL <- 8.0
FS_BASE  <- 7.5
FS_MIN   <- 7.0    # absolute minimum at final size

# ---- line widths (pt) -------------------------------------------------------
LW_THIN   <- 0.5
LW_BASE   <- 0.75
LW_STRONG <- 1.0

# ---- palette ------------------------------------------------------------------
ACCENT       <- "#1F5C8B"   # primary: EDGE, tracking, improvement
ACCENT_LIGHT <- "#D6E3EE"
INFER        <- "#7A3E65"   # secondary inferential: locked holdout, 95% CrI
INK <- "#1A1A1A"; G70 <- "#4D4D4D"; G60 <- "#6B6B6B"; G45 <- "#8F8F8F"
G30 <- "#B3B3B3"; G20 <- "#CDCDCD"; G10 <- "#E4E4E4"; G05 <- "#F2F2F2"
FIELD <- "#EEF2EC"; FIELD_LINE <- "#CBD5C8"
DIV_COOL <- "#174A73"; DIV_WARM <- "#B97A4E"

cool_ramp <- colorRamp(c("#FFFFFF", "#9DBCD6", DIV_COOL))
warm_ramp <- colorRamp(c("#FFFFFF", "#E2C3A9", DIV_WARM))
diverging_colour <- function(v, vmax) {
  x <- max(-1, min(1, v / vmax))
  m <- if (x < 0) cool_ramp(-x) else warm_ramp(x)
  rgb(m[1], m[2], m[3], maxColorValue = 255)
}
text_on <- function(col) {
  m <- col2rgb(col) / 255
  if (0.2126 * m[1] + 0.7152 * m[2] + 0.0722 * m[3] < 0.48) "white" else INK
}

# ---- number formatting --------------------------------------------------------
MINUS <- "\u{2212}"; EN <- "\u{2013}"
fnum <- function(x, d = 3, signed = FALSE) {
  s <- formatC(x, format = "f", digits = d)
  zero <- grepl("^-?[0.]+$", s)
  if (startsWith(s, "-")) {
    s <- if (zero) substring(s, 2) else paste0(MINUS, substring(s, 2))
  } else if (signed && !zero) {
    s <- paste0("+", s)
  }
  s
}
frange <- function(lo, hi, d = 3, signed = FALSE) {
  sep <- if (lo < 0 || hi < 0) " to " else EN
  paste0(fnum(lo, d, signed), sep, fnum(hi, d, signed))
}
finterval <- function(est, lo, hi, kind, d = 3, signed = FALSE) {
  stopifnot(kind %in% c("CI", "CrI"))           # never mixed
  paste0(fnum(est, d, signed), " [95% ", kind, " ", frange(lo, hi, d, signed), "]")
}

# ---- mm canvas (origin top-left) -------------------------------------------------
.CAN <- new.env()
canvas_open <- function(W, H) {
  .CAN$W <- W; .CAN$H <- H
  grid.newpage()
  pushViewport(viewport(xscale = c(0, W), yscale = c(0, H)))
}
canvas_close <- function() popViewport()
Y  <- function(y) .CAN$H - y
lwd <- function(pt) pt / 0.75                      # grid lwd unit = 1/96 in
LTY_LOS    <- "83"     # long dash
LTY_DASH   <- "43"
LTY_DOT    <- "13"

ln <- function(x, y, col = G60, lw = LW_THIN, lty = "solid", alpha = 1, cap = "butt") {
  grid.lines(x, Y(y), default.units = "native",
             gp = gpar(col = col, lwd = lwd(lw), lty = lty, alpha = alpha, lineend = cap))
}
rct <- function(x, y, w, h, fill = NA, col = NA, lw = LW_THIN, lty = "solid") {
  grid.rect(x, Y(y), w, h, default.units = "native", just = c("left", "top"),
            gp = gpar(fill = fill, col = col, lwd = lwd(lw), lty = lty))
}
circ <- function(x, y, r, fill = "white", col = INK, lw = LW_THIN, alpha = 1) {
  grid.circle(x, Y(y), r = unit(r, "mm"), default.units = "native",
              gp = gpar(fill = fill, col = if (is.na(col) || lw == 0) NA else col,
                        lwd = lwd(max(lw, 0.01)), alpha = alpha))
}
sqr <- function(x, y, r, fill = "white", col = INK, lw = LW_THIN) {
  grid.rect(x, Y(y), 2 * r, 2 * r, default.units = "native",
            gp = gpar(fill = fill, col = col, lwd = lwd(lw)))
}
poly <- function(x, y, fill) {
  grid.polygon(x, Y(y), default.units = "native", gp = gpar(fill = fill, col = NA))
}
arr <- function(x0, y0, x1, y1, col = G60, lw = LW_THIN, len = 1.5) {
  grid.lines(c(x0, x1), Y(c(y0, y1)), default.units = "native",
             arrow = arrow(angle = 22, length = unit(len, "mm"), type = "closed"),
             gp = gpar(col = col, fill = col, lwd = lwd(lw), lineend = "butt"))
}
.JUST <- list(left = 0, center = 0.5, right = 1, top = 1, bottom = 0)
txt <- function(x, y, label, size = FS_BASE, col = INK, ha = "left", va = "center",
                bold = FALSE, italic = FALSE, lh = 1.1, bg = NULL) {
  if (is.call(label) || is.name(label)) label <- as.expression(label)
  face <- if (bold && italic) "bold.italic" else if (bold) "bold" else if (italic) "italic" else "plain"
  g <- textGrob(label, x = unit(x, "native"), y = unit(Y(y), "native"),
                hjust = .JUST[[ha]], vjust = .JUST[[va]],
                gp = gpar(fontsize = size, col = col, fontface = face,
                          fontfamily = FONT, lineheight = lh))
  if (!is.null(bg)) {
    grid.rect(x = grobX(g, "west") + 0.5 * grobWidth(g), y = grobY(g, "south") + 0.5 * grobHeight(g),
              width = grobWidth(g) + unit(0.5, "mm"), height = grobHeight(g) + unit(0.5, "mm"),
              gp = gpar(fill = bg, col = NA))
  }
  grid.draw(g)
}
panel_letter <- function(x, y, L) txt(x, y, L, size = FS_PANEL, bold = TRUE, va = "top")

# ---- football-field language ----------------------------------------------------
HASH_HALF_SEP <- 6.17 / 2

# ---- export: vector PDF master + editable SVG + 1200-dpi TIFF + PNG preview -------
DEFAULT_OUTDIR <- file.path(getwd(), "output")

export_figure <- function(draw_fun, stem, W, H, outdir = DEFAULT_OUTDIR, tiff_dpi = 1200) {
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  f <- function(ext) file.path(outdir, paste0(stem, ext))
  win <- W / 25.4; hin <- H / 25.4

  grDevices::cairo_pdf(f(".pdf"), width = win, height = hin, family = FONT)
  draw_fun(); dev.off()

  if (requireNamespace("svglite", quietly = TRUE)) {
    svglite::svglite(f(".svg"), width = win, height = hin)       # text stays editable
  } else {
    grDevices::svg(f(".svg"), width = win, height = hin, family = FONT)  # text as outlines
    message("svglite not installed: SVG text will be outlined. install.packages('svglite')")
  }
  draw_fun(); dev.off()

  if (requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_tiff(f(paste0("_", tiff_dpi, "dpi.tif")), width = W, height = H, units = "mm",
                   res = tiff_dpi, compression = "lzw")
    draw_fun(); dev.off()
    ragg::agg_png(f("_preview.png"), width = W, height = H, units = "mm", res = 300)
    draw_fun(); dev.off()
  } else {
    grDevices::tiff(f(paste0("_", tiff_dpi, "dpi.tif")), width = W, height = H, units = "mm",
                    res = tiff_dpi, compression = "lzw", type = "cairo")
    draw_fun(); dev.off()
    grDevices::png(f("_preview.png"), width = W, height = H, units = "mm", res = 300, type = "cairo")
    draw_fun(); dev.off()
  }
  message("Wrote ", stem, " (.pdf, .svg, _", tiff_dpi, "dpi.tif, _preview.png) to ", normalizePath(outdir))
}
