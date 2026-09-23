# Running it on Windows

Double-click **setup.bat**.

That is the whole thing. It finds Python, sets everything up the first time,
and opens the website. It is also how you start it every day: run it again and
it skips straight past the parts that are already done.

`start.bat` is the same file under the name people look for.

## What it does, in order

1. **Finds Python**, and checks the version rather than just the name. It tries
   the `py` launcher first, then `python`. Both are version-checked on purpose:
   `python` on Windows is often a stub from the Microsoft Store that opens the
   Store instead of running anything, and it is on the PATH by default.
2. **Makes a private folder** for its parts, so nothing is installed into your
   system Python.
3. **Installs what it needs**, and only when that list has actually changed.
   Compared by the contents of `pyproject.toml` rather than its timestamp,
   because Windows reports timestamps to the minute and a pull followed by a
   run in the same minute looked unchanged.
4. **Starts**, and opens your browser.

If anything goes wrong it says so and waits, rather than closing the window
with the message still on it.

## Windows will ask about the firewall

The first time it starts, Windows asks whether to allow it through.

**Say yes for private networks.** That is what lets your phone reach it to
photograph pages. Leave public networks unticked.

If you say no by accident, undo it in Windows Security, under Firewall and
network protection, then Allow an app through firewall.

## If Python is missing

The file tells you, with two ways to fix it:

```
winget install Python.Python.3.12
```

or the installer from python.org. **Tick "Add python.exe to PATH"** on the
first screen. That box is off by default and is the single most common reason
a Python install appears not to work.

## Where to put the folder

Anywhere you like, except two places:

- **OneDrive**, which syncs every file the program writes and will fight it.
- **Program Files**, which needs administrator rights to write into.

Somewhere like `C:\HistoryLator` is ideal. The setup file says the same thing
if it cannot create its folder.

## No openssl needed

The certificate the phone camera needs is made in Python, so nothing has to be
installed for it. Earlier this shelled out to `openssl`, which Windows does not
have; on a Windows machine that would have meant no phone camera and no
explanation of why.

## What is not tested here

The batch file was written on Linux and its logic was exercised under Wine:
every branch, the version check, the install-only-when-changed test, the port
argument, and the failure path. The Python commands inside it were run against
a real Python.

What has not been done is a full install on an actual Windows machine, because
there was none to hand. If something does go wrong, it will be in the parts
Wine cannot stand in for: the Python installer, pip fetching packages, and the
firewall prompt.
