
.PHONY: run anim clean

EXEC = sim_cell_sorting

run:
	g++ -std=c++17 -Ofast main.cpp -lfftw3 -lm -o $(EXEC)
	./$(EXEC)

anim:
	python3 plot_results.py 

clean:
	rm -f $(EXEC) *.bin *.txt 
