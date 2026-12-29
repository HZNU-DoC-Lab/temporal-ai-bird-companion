# From the repository root: Rscript reproducibility/redraw.R
read_birds <- function(path) {
  read.csv(path, encoding="UTF-8", check.names=FALSE,
           stringsAsFactors=FALSE, na.strings=c("", "NA", "NaN", "nan"))
}
idx <- read_birds("data/figures/index.csv")
stopifnot(!anyDuplicated(idx$path))
for (i in seq_len(nrow(idx))) {
  d <- read_birds(idx$path[i])
  stopifnot(nrow(d)==idx$rows[i], ncol(d)==idx$columns[i])
}
dir.create("outputs", showWarnings=FALSE)
pdf("outputs/birds-replot.pdf", width=8, height=5)
x <- read_birds("data/figures/F01.csv")
par(mar=c(5,5,3,2))
barplot(xtabs(estimate ~ series + category, data=x), beside=TRUE,
        col=c("#327D81","#D06544","#6278A6","#855299"),
        legend.text=TRUE, args.legend=list(x="topright",cex=.75),
        ylab="Standardized MAE", ylim=c(0,1), main="Whole-condition prediction")
stopifnot(file.exists("data/figures/human/meg_duration.csv"))
z <- read_birds("data/figures/human/meg_duration.csv")
z <- subset(z, metric=="window_endpoint_distance")
plot(NA, xlim=c(1.4,3.8), ylim=range(0,z$low,z$high), xaxt="n",
     xlab="Target duration (s)", ylab="Endpoint distance (three minus one)",
     main="Pointwise 95% intervals, without multiplicity adjustment")
axis(1, at=sort(unique(z$total)))
abline(h=0, lty=2)
cols <- c(paired="#327D81",duration_HC3="#D06544")
pos <- z$total+ifelse(z$mode=="paired",-.04,.04)
segments(pos,z$low,pos,z$high,col=cols[z$mode],lwd=2)
points(pos,z$effect,col=cols[z$mode],pch=19)
legend("topleft",legend=names(cols),col=cols,pch=19,bty="n")
for (kind in c("eeg","meg")) {
  mode_id <- if(kind=="meg") "scale" else "scale_cue"
  d <- read_birds(sprintf("data/figures/human/%s_null.csv",kind))
  scores <- read_birds(sprintf("data/figures/human/%s_scores.csv",kind))
  s <- scores[scores$mode==mode_id & scores$context=="pooled",]
  v <- d$mae[d$mode==mode_id]
  stopifnot(length(v)==1000,nrow(s)==1)
  hist(v,breaks=24,main=paste(toupper(kind),mode_id),xlab="Shuffled MAE",
       col="#B8DCD7",border="white",xlim=range(v,s$model,s$total))
  abline(v=s$total,col="#3257AB",lwd=3)
  abline(v=s$model,col="#CF4A30",lty=2,lwd=2)
  legend("topright",legend=c("Total duration","AI"),col=c("#3257AB","#CF4A30"),lty=c(1,2),bty="n")
}
invisible(dev.off())
