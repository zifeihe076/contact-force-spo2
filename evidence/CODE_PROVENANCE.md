# Code generation and execution provenance

New experimental, runtime, receipt, validator and test code in this progress review was requested from Chrome ChatGPT. Prompts were typed sequentially in English, limited to three sentences and 200 characters; no local files were uploaded. Code blocks were copied and saved locally, sometimes with whitespace normalized. Interface mismatches were sent back as short code-fix requests. Experiments, tests and artifact inspection ran locally. Reports and scientific interpretation were written locally, not requested from the web model.

Conversations (private to the author's account):

- Initial model and gate work: https://chatgpt.com/c/6b0c6f3a-c15c-83ea-b289-02bb4d6ed4a6
- Evaluation and orchestration: https://chatgpt.com/c/6b0ddb14-02d0-83ea-aa71-ba75a41eff0d
- Receipts and validation: https://chatgpt.com/c/6b0ddd4b-0770-83ea-96ad-a4f11e840384
- Tests: https://chatgpt.com/c/6b0ddd7b-6070-83e9-bb19-d9d68ef824b5

The typed-prompt log records 54 attempts, including canceled/retried delivery. Attempt 32 was left unsent in the old composer and cleared; 33 delivered the same text to the receipt conversation. Requests 26 and 28 were stopped while recovering stalled responses. This log is a record of typed prompts, not a claim that every attempt received a code response. All logged prompts passed the length/language/sentence checks. No response text or delivery history is fabricated.

The 33 frozen Chapter 5/force-only/native core files and existing reproduction utilities were inherited unchanged from the previously verified reproduction package. The latter were created during the earlier, explicitly authorized exception allowing local coding. This progress review does not claim they were newly authored through Chrome. Environment installation, file organization, data/config manifests, document writing and packaging are local operations.

Final code replaces drafts that assumed wrong split APIs, stopping criteria, dataframe schemas or return fields. Actual validation includes unchanged split keys, training-only statistics, all 108 checkpoint replays, source-derived features, policy traces, exception/output guards and receipt tampering tests. The submitted execution logs and hashes identify the tested code and artifacts; web comments saying not execution-tested describe the state when the code was generated.
