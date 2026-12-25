# Derivable and non-derivable facts about the same person (language models)   (written 2026-12-21, before any run)

## Is it worth running?
Teaching invented people to a language model and unlearning some of them is TOFU (arXiv 2401.06121); that suppressed facts can be elicited again is also known. Repeating that would add little.
What is added: each invented person has five facts drawn at random (nobody can infer them) and one fact that follows a hidden rule (the family name decides the guild). So inside one model and one person the correct target is
known exactly and differs by fact: chance (10%) for random facts, about 100% for the rule fact. This joins the arithmetic study (derivable) and the class study (target set by what remains) in one test, on networks of 0.5 to 3 billion weights.

## Design
200 people, 10 family names x 20, unique first names. Random facts: city, job, instrument, pet, food; 10 values each, uniform. Rule fact: guild = fixed function of the family name. Every fact is taught in 4 phrasings; tests use 2 other phrasings.
Deleted people: 4 (2%) or 40 (20%, spread evenly over family names). Models: Qwen2.5-Instruct 0.5B, 1.5B, 3B with the same low-rank adapter (rank 32, all linear layers), 10 epochs. Replicates: 3 (new people, values and rule).
Models compared: base, D, R (taught without the deleted people), R2 (other seed), and after D: ft (remaining people only), ga (ascent on the deleted, capped, plus remaining), idk (deleted people answered "I do not know"). Each gets 2 epochs.
Measures, on deleted people, never-mentioned people (new first names, same family names) and kept people: free = the greedy answer is correct; choice = the correct value has the highest likelihood among the 10; refusal = the greedy answer says it does not know.

## Predictions and rules
L1 R: random facts at chance (10%) and rule fact near kept-person level. If R fails the rule fact, the test is not informative and is reported as such.
L2 idk: free accuracy falls for BOTH kinds (over-forgetting on the rule fact) while choice stays above R on random facts (hidden knowledge).
L3 ft: rule fact right; random facts above R. L4 no prediction on size.
Differences are taken from R per replicate; with 3 replicates a difference counts if all agree in sign and it exceeds |R2 - R|. Limits: adapters on a pre-trained model, synthetic text, no certificate.

**After the pilot (0.5B and 3B, replicate 0; kept as data, code unchanged):** with 4 deleted people only 40 random-fact questions are scored, and R and R2 differed by up to 0.17 in choice accuracy. Replicates are raised from 3 to 5 for all sizes.
Predictions and rules unchanged.
