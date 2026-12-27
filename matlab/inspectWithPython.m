function result = inspectWithPython(inputFile,side,grader)
% Use the installed RetinaAI Python environment. No file upload or shell invocation.
if nargin < 3, grader = 'mixed'; end
root = fileparts(fileparts(mfilename('fullpath')));
if int64(py.sys.path.count(root)) == 0
    insert(py.sys.path,int32(0),root);
end
module = py.importlib.import_module('tools.bridge');
result = jsondecode(char(module.inspect_image(char(inputFile),char(side),char(grader))));
end
