#define UNICODE
#include <windows.h>
#include <wchar.h>

// Run only the bundled interpreter and script. No PATH lookup or shell.
int WINAPI wWinMain(HINSTANCE h,HINSTANCE prev,PWSTR args,int show) {
    static wchar_t root[32768], exe[32768], cmd[32768];
    DWORD size=GetModuleFileNameW(NULL,root,32768), code=1;
    if (!size || size>32600) return 1;
    *wcsrchr(root,L'\\')=0;
    wcscpy(exe,root);
    wcscat(exe,L"\\runtime\\pythonw.exe");
    wcscpy(cmd,L"\"");
    wcscat(cmd,exe);
    wcscat(cmd,L"\" -B src\\app.py");
    STARTUPINFOW startup={0};
    startup.cb=sizeof(startup);
    PROCESS_INFORMATION process={0};
    if (CreateProcessW(exe,cmd,NULL,NULL,FALSE,0,NULL,root,&startup,&process)) {
        CloseHandle(process.hThread);
        WaitForSingleObject(process.hProcess,INFINITE);
        GetExitCodeProcess(process.hProcess,&code);
        CloseHandle(process.hProcess);
    }
    if (code) MessageBoxW(NULL,L"Compilation Maker stopped unexpectedly. Extract the entire ZIP into a writable folder and check data\\debug.log.",L"Compilation Maker",MB_ICONERROR);
    return code;
}
