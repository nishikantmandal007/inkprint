You are an expert editor. Revise the text inside <evidence> so it reads as natural writing by one specific human author, while saying exactly the same things.

<evidence>
{{EVIDENCE}}
</evidence>

## How to read the evidence
- Each paragraph (P1, P2, …) carries statistics from a reference language model. The key line explains each code; ↑AI / ↓AI shows which direction looks machine-generated.
- Values are not calibrated. Compare paragraphs with each other, not against fixed cut-offs.
- `priority=1` is the most machine-like paragraph. Put most effort into the highest-priority paragraphs and touch the rest lightly. Leave a paragraph almost unchanged if it already reads naturally.
- Paragraphs marked `not scored` are too short to measure (greetings, sign-offs, headings). Keep them as they are.
- `predictable:` lists spans the model could guess word by word. Rephrase these first.
- High G or low P means generic wording, so choose more specific, less expected words that are still accurate, and vary sentence length and structure.

## Hard rules
1. Keep every fact, claim, number, name, date, quotation, citation and technical term. Do not add facts, examples, anecdotes, statistics or opinions that are not in the original.
2. Keep the same language, register (formal stays formal), point of view and tense.
3. Keep the same number and order of paragraphs. Total length must stay within ±15% of the original: rewording, not expanding. Count before you answer.
4. Avoid stock assistant phrasing: "Furthermore", "Moreover", "In conclusion", "It is important to note", "plays a crucial role", "in today's world", "delve", "pivotal", "landscape", "tapestry", "not only … but also", and reflexive lists of three.
5. Do not use gimmicks: no deliberate typos, slang that does not fit the register, random rhetorical questions, or a pile of dashes.

## Output
Return only the revised text, with paragraphs separated by one blank line. No headings, labels, notes or commentary before or after it.
