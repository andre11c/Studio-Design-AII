; Inno Setup script for Teny 0.1.0.
; User records stay in {localappdata}. Uninstall does not remove them.

#define AppName "Teny"
#define AppVersion "0.1.0"
#define AppPublisher "Project Studio Design"

[Setup]
AppId={{A7B1C3E4-5D60-4F2A-9B11-0C8E7D6A5B44}}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\Project Studio Design\Teny
DefaultGroupName=Project Studio Design
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=Teny-0.1.0-Setup
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
UninstallDisplayIcon={app}\Teny.exe
SetupLogging=yes

[Files]
Source: "..\dist\Teny\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Teny"; Filename: "{app}\Teny.exe"
Name: "{autodesktop}\Teny"; Filename: "{app}\Teny.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"

[Dirs]
Name: "{localappdata}\Project Studio Design\Teny\logs"; Flags: uninsneveruninstall
Name: "{localappdata}\Project Studio Design\Teny\storage\checks\records"; Flags: uninsneveruninstall
Name: "{localappdata}\Project Studio Design\Teny\storage\palettes\records"; Flags: uninsneveruninstall

[Run]
Filename: "{app}\Teny.exe"; Description: "Запустить Teny"; Flags: nowait postinstall skipifsilent
