echo =================================
echo Gallium: Shared Memory Support
echo for Linux
echo by onnx4144
echo =================================
echo INFO: Building...
gcc -shared -fPIC -O2 -o gallium.so gallium.c -ldl
echo INFO: Building was successful!
echo INFO: Done!
