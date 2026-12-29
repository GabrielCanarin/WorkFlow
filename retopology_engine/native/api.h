// How a function is handed out by the library: with a plain C name.
#pragma once
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
