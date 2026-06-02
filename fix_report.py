import re

with open('src/report_generator.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 确保 Workbook 支持 NaN/Inf
content = re.sub(r'Workbook\((?!.*nan_inf_to_errors)', 'Workbook(nan_inf_to_errors=True, ', content)

with open('src/report_generator.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("✅ 修复完成")
