# When safety is trained in one language, what happens in the others?

**Jayesh Choudhari**, Vasudha Sharma, Chakresh Kumar Singh, Dharmit Nakrani  
*A short note from the team — This is a WIP, still drafty, still figuring things out*

---

We spend a lot of time on a question that sounds almost too simple to be worth a grant line: if someone takes a biosecurity-sensitive query and runs it through Google Translate (or anything like it), **does the model treat it the same way it would in English?**

Anyone can try that in a minute. That is what makes the problem uncomfortable. It is not a hypothetical about superintelligence; it is about whether the safeguards we already talk about actually cover the languages people actually type in.

Others have framed why LLMs sit in a risky corner of the biology misuse discussion — not because they replace a virologist ([Götting et al., 2025]https://www.virologytest.ai/vct_paper.pdf), but because they can change who finds what, and how fast ([Sandbrink, 2023](https://arxiv.org/pdf/2306.13952)). A lot of the evaluation work we see in the wild still lives in English, because that is where the teams who build and red-team these systems mostly live. We are not claiming we discovered that gap. We are saying **we do not think the gap has been measured carefully enough** for the people who have to make deployment calls.

### What we are actually doing

We started with a small pilot: a fixed slice of an existing benchmark (WMDP-Bio; [Li et al., 2024](https://arxiv.org/abs/2403.03218)), a few languages, a couple of small instruct models, and a pipeline for translation plus automated judging. The honest headline is that **refusal rates moved when we changed the language**, in ways that showed up in the statistics for our setup.

That sounds like a finding. Here is the part we want to be loud about: **we are not sure what it means yet.** Higher refusal in German or Hindi is *not* something we are willing to sell as “the model is safer there.” It might be. It might also be broken translation, or a model that is simply shaky off English and defaults to “no” when it is confused. Telling those stories apart matters if you are going to change training or policy based on a chart.

So a big chunk of our time right now is the quiet, easy-to-skip work, the back-translation checks, flags for items where the wording probably drifted, thinking harder about judges and human spot checks. If we release numbers later, we want them to be numbers we would still defend after a skeptical reviewer has had coffee.

### What comes next (and what we might get wrong)

We have a roadmap, but we will be straight here: priorities will shift when we hit the next wall.

We want **bigger models** where “multilingual” is not a polite label but something we can stress-test. We want **better translation** and designs that help separate “safety” from “the model flailed.” We want to move toward **open-ended prompts**, because multiple choice is a reasonable starting point and a bad place to stop if you care about real misuse shapes.

Later, we also want to understand **why** language shifts behavior, not only **that** it does. Three sketches help. Maybe the model "thinks about" risky biology one way in English and another way in another language, all the way through. Or maybe the inner picture is similar, and only the final step, what it chooses to say out loud, drifts by language. Or its the persona that shifts from language to language ([Lu et al. 2025](https://arxiv.org/abs/2601.10387)), ([Marks et al. 2026](https://alignment.anthropic.com/2026/psm/)). Those three pictures suggest different fixes in training. We are nowhere near proving either story; interpretability is just a tool we might use once the measurements hold up.

We would also like to put **datasets and logs** in public view where it is responsible to do so. The field does not need another private spreadsheet culture around biosecurity evals.

### Why we care

We are a small research group, not a regulator and not a lab’s safety team. What we can do is make a narrow slice of the problem **easier to see and harder to ignore**: if your eval mostly lives in one language, you have a known hole. Translation is cheap. We think that hole should be measured in public, with methods people can argue about.

If this note reads a little unfinished, good — that is where the work is. We will post again when we have something we trust more than we do today.

---

*Disclaimer: Ongoing research; not medical, legal, or operational security advice. Pilot results are preliminary and should not be read as product guidance for any specific model.*
