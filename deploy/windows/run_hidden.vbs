' run_hidden.vbs - launch a command line with NO visible window.
' Used by the scheduled tasks so PowerShell / python never flash a console on
' screen. wscript.exe itself is windowless; WshShell.Run(cmd, 0, False) starts the
' target with SW_HIDE (0) and does not wait. The whole command is passed as a single
' quoted argument (WScript.Arguments(0)).
Dim cmd
If WScript.Arguments.Count = 0 Then WScript.Quit 1
cmd = WScript.Arguments(0)
CreateObject("WScript.Shell").Run cmd, 0, False
