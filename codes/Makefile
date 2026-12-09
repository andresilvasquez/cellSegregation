
.PHONY: run anim clean

EXEC = sim_cell_sorting

CXX = g++
CXXFLAGS = -std=c++17 -Ofast -fopenmp
LIBS = -lfftw3_threads -lfftw3 -lm

run:
	$(CXX) $(CXXFLAGS) main.cpp $(LIBS) -o $(EXEC)
	OMP_NUM_THREADS=4 ./$(EXEC)

anim:
	python3 plot_anim.py

clean:
	rm -f $(EXEC)
