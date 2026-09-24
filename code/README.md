# Code

Only audited analysis and quality-assurance scripts should be placed in this directory.

Before publication, scripts should be checked for:

- hard-coded local filesystem paths;
- credentials or tokens;
- internal chat/prompt/debugging text unrelated to scientific execution;
- references to restricted source files that could facilitate redistribution;
- stale exploratory code that did not contribute to the reported workflow; and
- version drift relative to the final manuscript and supplement.

The final tagged release should contain the exact scripts needed to reconstruct the non-restricted analysis outputs from independently obtained source data.
