[Setup]
AppName=FissurAI
AppVersion=1.0
DefaultDirName={localappdata}\Programs\FissurAI
DefaultGroupName=FissurAI
PrivilegesRequired=lowest
OutputBaseFilename=FissurAI_Setup
Compression=lzma2
SolidCompression=yes
[Files]
Source: "dist\FissurAI\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs
[Icons]
Name: "{group}\FissurAI"; Filename: "{app}\FissurAI.exe"
Name: "{userdesktop}\FissurAI"; Filename: "{app}\FissurAI.exe"
