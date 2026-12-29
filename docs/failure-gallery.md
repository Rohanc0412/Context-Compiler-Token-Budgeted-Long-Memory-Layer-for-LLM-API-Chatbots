# Three ways to inspect a selector

## When recent messages crowd out a name

Open **Compare**, choose **Long-range recall**, set 256 tokens and select Adaptive. In the recorded v1 run, recent used 252 tokens and answered “Unspecified.” Adaptive used 141 and recovered Periwinkle. Expand message 1 in the source inspector. At 1,024 tokens both strategies have more room. See the [captured result](compare.png).

## When an edit loses its source

In the original 100-pair replay, recent kept 89 complete previous answers. V1 kept 64 and v2 kept 72. This is a retention failure, independent of answer correctness. For a fictional reproduction, have the model write a multi-paragraph invitation containing a venue near the end. Lower the input limit to 256 and request “Rewrite the previous invitation in one sentence and preserve the venue.” Inspect the selected text for the venue before judging the reply. The entire invitation can exceed the available space. A topically similar excerpt can lose the important detail. The exact wording varies by run.

## When the right answer conceals old evidence

Choose **Changed plans**. Friday in Bristol was superseded by Tuesday at 11 AM in York. In the v1 control, both replies said Tuesday at 11 AM in York. Recent retained both versions, while adaptive removed the stale schedule. Check the reply and the prompt separately. A correct answer in this case cannot establish robust correction handling.

These examples are fictional or aggregate-only. [Historical replay counts](studies/v2/historical-r2.json) · [Original six controls](fictional-controls.json).
