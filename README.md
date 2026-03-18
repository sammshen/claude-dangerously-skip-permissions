Claude code prevents skipping permission checks when running under sudo user. 
```text
--dangerously-skip-permissions cannot be used with root/sudo privileges for security reasons
```

Run the wrapper with: 
```python
python claude-wrap.py
```
