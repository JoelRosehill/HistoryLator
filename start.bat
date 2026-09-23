@echo off
REM  The everyday name for the same thing. setup.bat sets up if needed, then
REM  starts, so there is only one file to keep working.
call "%~dp0setup.bat" %*
