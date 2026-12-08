def grid_game(s):
    rows, cols = map(int, s.split())
    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            if s[i * cols + j] == '1':
                for r in range(i, rows):
                    for c in range(j, cols):
                        dp[i][j] += dp[r][c]
                        dp[r][c] += 1

    return dp[0][0], dp[3][3]

s = input()
result = grid_game(s)
print(*result)
