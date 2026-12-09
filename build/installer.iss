; Inno Setup script for QibVision (https://jrsoftware.org/isinfo.php - Inno Setup 6.3 or newer)
; Compile after the PyInstaller build:   ISCC.exe build\installer.iss
; Output: dist\QibVision_Setup_<version>.exe  (+ .bin slices when the package is larger than 2 GB)

#define MyAppName "QibVision"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "QibCode"
#define MyAppURL "https://qibcode.com"
#define MyAppExeName "QibVision.exe"

[Setup]
AppId={{7E4C2B1A-5C2D-4B4E-9F6A-2B8E1D3C9A71}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\QibCode\{#MyAppName}
DefaultGroupName=QibCode
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
LicenseFile=
OutputDir=..\dist
OutputBaseFilename=QibVision_Setup_{#MyAppVersion}
SetupIconFile=..\qibvision\assets\icon.ico
WizardStyle=modern
WizardSmallImageFile=..\qibvision\assets\wizard_small.bmp
; the application folder contains torch (several GB): fast LZMA2 keeps the build time reasonable
Compression=lzma2/fast
SolidCompression=yes
DiskSpanning=yes
DiskSliceSize=max
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; per-user install by default (no admin rights needed); the dialog lets you choose "all users"
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\QibVision\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal"
