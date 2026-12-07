# VS Code setup (buttons se run karein)

1. VS Code mein folder kholein: `File > Open Folder > hand-direction-vscode`
2. Python extension install karein (VS Code poochega, "Install" dabayein).
3. Terminal kholein (`Ctrl+\``) aur dependencies install karein:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt pytest
   ```
4. Interpreter select karein: `Ctrl+Shift+P` > "Python: Select Interpreter" > `.venv` wala.

## Testing ke buttons
- **Left sidebar > Testing (beaker icon)**: saare tests ek jagah dikhenge, ek click se run.
- **Run and Debug (Ctrl+Shift+D)** > dropdown se chunein:
  - `1. Run ALL checks` : tests + demo, ek saath
  - `2. Offline demo` : webcam ke bina
  - `3. Live webcam app` : camera chalega, `q` dabakar band karein
- **Ctrl+Shift+B**: default task "Run all checks" chalega.
- **Terminal > Run Task**: sab tasks ki list.

## Sir ke saamne steps
1. Ctrl+Shift+B: tests + demo (PASS dikhayein).
2. Run and Debug > "3. Live webcam app": 8 directions dikhayein.
3. Fist dikhayein: "Finger not extended".
